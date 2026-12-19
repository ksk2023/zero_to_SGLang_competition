"""Async OpenAI-compatible VLM client tuned for SGLang RadixAttention & XGrammar.

Features:
1. Strict SharedVisualPrefix builder so multiple specialist agents share byte-identical
   [system + image_url] prefixes to maximize SGLang RadixAttention KV-cache hits.
2. Async fan-out concurrency with semaphore throttling (auto-uses httpx if installed,
   otherwise falls back cleanly to stdlib urllib in a thread pool).
3. Native XGrammar `response_format={"type": "json_schema", ...}` support.
4. Built-in MockVLMClient for zero-GPU pre-competition pipeline & ablation verification.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from spotgoof.config import BackendConfig
from spotgoof.schemas import extract_json_object
from spotgoof.stage0_preprocess import ExtractedFrame, encode_image_data_url

try:
    import httpx  # type: ignore
except ImportError:
    httpx = None


@dataclass
class VLMCallStats:
    stage_name: str
    latency_sec: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    prefix_aligned: bool = False


@dataclass
class VLMResponse:
    raw_text: str
    parsed: Dict[str, Any]
    stats: VLMCallStats


@dataclass
class SharedVisualPrefix:
    """Immutable multimodal prefix shared across Stage 1 and global-frame specialists."""

    system_prompt: str
    image_content_blocks: List[Dict[str, Any]]
    frame_timestamps: List[float]

    @classmethod
    def from_frames(
        cls, system_prompt: str, frames: List[ExtractedFrame]
    ) -> "SharedVisualPrefix":
        blocks: List[Dict[str, Any]] = []
        for idx, fr in enumerate(frames):
            blocks.append(
                {
                    "type": "text",
                    "text": f"[全局关键帧 #{idx+1} | t={fr.timestamp_sec:.2f}s]",
                }
            )
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(fr.path)},
                }
            )
        return cls(
            system_prompt=system_prompt,
            image_content_blocks=blocks,
            frame_timestamps=[f.timestamp_sec for f in frames],
        )

    def build_messages(
        self, tail_instruction: str, align_prefix: bool = True
    ) -> List[Dict[str, Any]]:
        if align_prefix:
            # Byte-identical [system + visual prefix], varying only the appended instruction
            return [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": list(self.image_content_blocks)
                    + [{"type": "text", "text": tail_instruction}],
                },
            ]
        # Non-aligned variant (used in Exp-1~Exp-3 vs Exp-4 RadixAttention comparison)
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": tail_instruction}]
                + list(self.image_content_blocks),
            },
        ]


def build_image_messages(
    system_prompt: str,
    images: List[tuple[str, str]],
    instruction: str,
) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    for label, img_path in images:
        content.append({"type": "text", "text": label})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(img_path)},
            }
        )
    content.append({"type": "text", "text": instruction})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


class SGLangAsyncClient:
    """Async OpenAI-compatible client for SGLang Server (or any compatible VLM endpoint)."""

    def __init__(self, cfg: BackendConfig) -> None:
        self.cfg = cfg
        self._sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
        self.call_history: List[VLMCallStats] = []

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.cfg.model_name,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.use_json_schema and json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": json_schema,
            }
        return payload

    def _post_sync(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"SGLang HTTP {e.code} from {url}: {detail[:600]}") from e

    async def chat_json(
        self,
        stage_name: str,
        messages: List[Dict[str, Any]],
        json_schema: Optional[Dict[str, Any]] = None,
        prefix_aligned: bool = False,
    ) -> VLMResponse:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload = self._build_payload(messages, json_schema=json_schema)

        async with self._sem:
            t0 = time.perf_counter()
            if httpx is not None:
                async with httpx.AsyncClient(timeout=self.cfg.timeout_sec) as client:
                    resp = await client.post(
                        url,
                        json=payload,
                        headers={"Authorization": f"Bearer {self.cfg.api_key}"},
                    )
                    if resp.status_code >= 400:
                        raise RuntimeError(
                            f"SGLang HTTP {resp.status_code} from {url}: {resp.text[:600]}"
                        )
                    data = resp.json()
            else:
                data = await asyncio.to_thread(self._post_sync, url, payload)
            elapsed = round(time.perf_counter() - t0, 3)

        text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        usage = data.get("usage", {}) or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(
            prompt_details.get("cached_tokens", usage.get("cached_tokens", 0)) or 0
        )

        stats = VLMCallStats(
            stage_name=stage_name,
            latency_sec=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            prefix_aligned=prefix_aligned,
        )
        self.call_history.append(stats)
        return VLMResponse(
            raw_text=text,
            parsed=extract_json_object(text),
            stats=stats,
        )

    def summarize_metrics(self) -> Dict[str, Any]:
        total_prompt = sum(c.prompt_tokens for c in self.call_history)
        total_completion = sum(c.completion_tokens for c in self.call_history)
        total_cached = sum(c.cached_tokens for c in self.call_history)
        return {
            "num_vlm_calls": len(self.call_history),
            "sum_call_latency_sec": round(sum(c.latency_sec for c in self.call_history), 3),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": total_cached,
            "cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
            "per_call": [c.__dict__ for c in self.call_history],
        }


class MockVLMClient(SGLangAsyncClient):
    """Deterministic zero-GPU mock backend for end-to-end engineering dry-runs."""

    def __init__(self, cfg: BackendConfig, context_hint: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.context_hint = context_hint or {}

    async def chat_json(
        self,
        stage_name: str,
        messages: List[Dict[str, Any]],
        json_schema: Optional[Dict[str, Any]] = None,
        prefix_aligned: bool = False,
    ) -> VLMResponse:
        async with self._sem:
            # Simulate realistic latency difference between prefix-cached & uncached calls
            sim_delay = 0.04 if (prefix_aligned and self.cfg.enable_radix_prefix_alignment) else 0.09
            await asyncio.sleep(sim_delay)

        duration = float(self.context_hint.get("duration_sec", 5.0))
        windows = self.context_hint.get("anomaly_windows") or [
            {"t_start": round(duration * 0.3, 2), "t_end": round(duration * 0.7, 2)}
        ]
        w0 = windows[0]
        t_s, t_e = float(w0["t_start"]), float(w0["t_end"])
        mid = round((t_s + t_e) / 2.0, 2)

        if stage_name == "exp0_baseline":
            # Mock single-model baseline: coarser box & lower confidence
            parsed = {
                "has_goof": True,
                "goof_events": [
                    {
                        "t_start": max(0.0, round(t_s - 0.5, 2)),
                        "t_end": min(duration, round(t_e + 0.5, 2)),
                        "keyframe_sec": mid,
                        "bbox_1000": [150, 180, 850, 860],
                        "level": "L2",
                        "sub_type": "L2_LOCAL_FLICKER",
                        "confidence": 0.58,
                        "description": "[Mock Baseline] 画面主体存在局部视觉异常与形变",
                        "sarcastic_comment": "这段画面好像有点不对劲，但单模型没看太清",
                    }
                ],
            }
        elif stage_name == "stage1_scout":
            parsed = {
                "video_style": "ai_single_clip",
                "entity_ledger": [
                    {
                        "shot_id": 1,
                        "t_sec": round(duration * 0.2, 2),
                        "characters_and_wardrobe": "画面主体人物/对象初始轮廓与服饰状态正常",
                        "accessories_and_held_props": "手部及交互道具初始位置清晰",
                        "scene_background_notes": "背景结构稳定",
                    }
                ],
                "suspect_windows": [
                    {
                        "t_start": t_s,
                        "t_end": t_e,
                        "roi_bbox_1000": [240, 320, 720, 800],
                        "reason": "帧差突变与局部边缘纹理异常，建议时空变焦深查",
                        "suspected_level": "L2",
                    }
                ],
            }
        elif stage_name.startswith("stage2_"):
            role = stage_name.replace("stage2_", "")
            if "temporal" in role:
                parsed = {
                    "specialist_role": "temporal_zoom_inspector",
                    "findings": [
                        {
                            "t_start": t_s,
                            "t_end": t_e,
                            "keyframe_sec": mid,
                            "bbox_1000": [220, 340, 680, 780],
                            "level": "L2",
                            "sub_type": "L2_OBJECT_PERMANENCE",
                            "confidence": 0.84,
                            "description": "[Mock Temporal Zoom] 加密宫格逐帧比对显示该区间局部出现异物形变/穿模",
                            "sarcastic_comment": "逐帧一拉近，这局部变形直接原地露馅！",
                        }
                    ],
                }
            elif "spatial" in role:
                parsed = {
                    "specialist_role": "spatial_roi_inspector",
                    "findings": [
                        {
                            "t_start": t_s,
                            "t_end": t_e,
                            "keyframe_sec": mid,
                            "bbox_1000": [260, 360, 660, 760],
                            "level": "L1",
                            "sub_type": "L1_ANATOMY",
                            "confidence": 0.79,
                            "description": "[Mock Spatial ROI] 2x 放大区域检测到边缘几何扭曲与接触面融合异常",
                            "sarcastic_comment": "2倍电子显微镜放大，这结构属实反物理了",
                        }
                    ],
                }
            elif "global_plausibility" in role:
                parsed = {
                    "specialist_role": "global_plausibility_inspector",
                    "findings": [
                        {
                            "t_start": t_s,
                            "t_end": t_e,
                            "keyframe_sec": mid,
                            "bbox_1000": [220, 300, 740, 820],
                            "level": "L1",
                            "sub_type": "L1_ANATOMY",
                            "confidence": 0.68,
                            "description": "[Mock Global L1] 全局单帧巡检发现疑似局部结构或接触面形变",
                            "sarcastic_comment": "单帧看着就有点别扭，建议拉近复查",
                        }
                    ],
                }
            elif "global_physics" in role:
                parsed = {
                    "specialist_role": "global_physics_inspector",
                    "findings": [
                        {
                            "t_start": t_s,
                            "t_end": t_e,
                            "keyframe_sec": mid,
                            "bbox_1000": [200, 320, 720, 800],
                            "level": "L2",
                            "sub_type": "L2_LOCAL_FLICKER",
                            "confidence": 0.72,
                            "description": "[Mock Global L2] 全局跨帧比对检测到局部纹理异常与连续性断裂",
                            "sarcastic_comment": "前后帧一对比，局部画风明显跑偏了",
                        }
                    ],
                }
            else:
                parsed = {
                    "specialist_role": "cross_shot_and_prop_inspector",
                    "findings": [],
                }
        elif stage_name == "stage3_critic":
            candidates = self.context_hint.get("critic_candidates") or []
            verdicts = []
            for idx, c in enumerate(candidates):
                verdicts.append(
                    {
                        "candidate_index": idx,
                        "keep": idx == 0 or float(c.get("confidence", 0.5)) >= 0.75,
                        "calibrated_confidence": min(0.95, round(float(c.get("confidence", 0.7)) + 0.06, 2)),
                        "refined_bbox_1000": c.get("bbox_1000", [240, 350, 660, 760]),
                        "defense_hypothesis": "辩护假设：是否仅为快速动作导致的运动模糊或视角遮挡？",
                        "rebuttal": "反驳核验：相邻多帧轮廓均呈非刚体撕裂/异物浮现，排除普通运动模糊。",
                        "final_description": c.get("description", "确认存在明显局部穿帮"),
                        "final_sarcastic_comment": c.get("sarcastic_comment", "AI 显微镜实锤，这波穿帮逃不掉！"),
                    }
                )
            parsed = {"verdicts": verdicts}
        else:
            parsed = {}

        prompt_tok = 2200
        cached_tok = 1760 if (prefix_aligned and self.cfg.enable_radix_prefix_alignment) else 0
        stats = VLMCallStats(
            stage_name=stage_name,
            latency_sec=sim_delay,
            prompt_tokens=prompt_tok,
            completion_tokens=180,
            cached_tokens=cached_tok,
            prefix_aligned=prefix_aligned,
        )
        self.call_history.append(stats)
        return VLMResponse(
            raw_text=json.dumps(parsed, ensure_ascii=False),
            parsed=parsed,
            stats=stats,
        )

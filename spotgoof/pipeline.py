"""End-to-end SpotGoof-Agent pipeline supporting Exp-0 through Exp-4 ablation modes."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from spotgoof.config import SpotGoofConfig, load_config
from spotgoof.prompts import (
    SHARED_SYSTEM_PROMPT,
    build_exp0_baseline_instruction,
    build_stage1_scout_instruction,
    build_stage2_cross_shot_instruction,
    build_stage2_global_physics_instruction,
    build_stage2_global_plausibility_instruction,
    build_stage2_spatial_roi_instruction,
    build_stage2_temporal_zoom_instruction,
    build_stage3_critic_instruction,
)
from spotgoof.schemas import (
    CRITIC_VERDICT_SCHEMA,
    DIRECT_BASELINE_SCHEMA,
    ENTITY_LEDGER_SCHEMA,
    GOOF_LEVELS,
    GOOF_SUBTYPES,
    SPECIALIST_FINDINGS_SCHEMA,
    DetectionReport,
    GoofEvent,
    clamp_bbox_1000,
    clamp_time_range,
)
from spotgoof.sglang_client import (
    MockVLMClient,
    SGLangAsyncClient,
    SharedVisualPrefix,
    build_image_messages,
)
from spotgoof.stage0_preprocess import (
    Stage0Bundle,
    build_contact_sheet,
    build_roi_zoom_crop,
    extract_frame_at,
    extract_uniform_keyframes,
    probe_video,
    run_stage0,
)


def _temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(1e-6, max(a_end, b_end) - min(a_start, b_start))
    return inter / union


def _normalize_raw_event(
    raw: Dict[str, Any], duration: float, stage_tag: str
) -> Optional[GoofEvent]:
    if not isinstance(raw, dict):
        return None
    t_s, t_e, mid = clamp_time_range(raw.get("t_start"), raw.get("t_end"), duration)
    kf = raw.get("keyframe_sec")
    try:
        kf_val = round(max(t_s, min(t_e, float(kf))), 2) if kf is not None else mid
    except (TypeError, ValueError):
        kf_val = mid

    level = str(raw.get("level", "L2"))
    if level not in GOOF_LEVELS:
        level = "L2"
    sub_type = str(raw.get("sub_type", "L2_LOCAL_FLICKER"))
    if sub_type not in GOOF_SUBTYPES:
        sub_type = "L2_LOCAL_FLICKER"
    try:
        conf = max(0.0, min(1.0, float(raw.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5

    return GoofEvent(
        t_start=t_s,
        t_end=t_e,
        keyframe_sec=kf_val,
        bbox_1000=clamp_bbox_1000(raw.get("bbox_1000")),
        level=level,
        sub_type=sub_type,
        confidence=round(conf, 3),
        description=str(raw.get("description", "")).strip() or "检测到视觉异常穿帮",
        sarcastic_comment=str(raw.get("sarcastic_comment", "")).strip(),
        evidence_stage=stage_tag,
    )


def _merge_candidates(events: List[GoofEvent], iou_thr: float = 0.35) -> List[GoofEvent]:
    """Deduplicate overlapping specialist findings, keeping highest confidence first."""
    sorted_ev = sorted(events, key=lambda x: x.confidence, reverse=True)
    merged: List[GoofEvent] = []
    for ev in sorted_ev:
        matched = False
        for kept in merged:
            tiou = _temporal_iou(ev.t_start, ev.t_end, kept.t_start, kept.t_end)
            if tiou >= iou_thr and ev.level == kept.level:
                # Expand time envelope slightly if corroborated
                kept.t_start = round(min(kept.t_start, ev.t_start), 2)
                kept.t_end = round(max(kept.t_end, ev.t_end), 2)
                matched = True
                break
        if not matched:
            merged.append(ev)
    merged.sort(key=lambda x: x.t_start)
    return merged


def _compute_health_scores(events: List[GoofEvent]) -> tuple[int, Dict[str, int]]:
    dims = {
        "人体与几何结构": 98,
        "物理规律与动态": 98,
        "跨镜头连贯性": 98,
        "局部纹理真实度": 98,
    }
    for ev in events:
        penalty = int(round(28 * ev.confidence))
        if ev.sub_type in ("L1_ANATOMY",):
            dims["人体与几何结构"] = max(20, dims["人体与几何结构"] - penalty)
        elif ev.sub_type in ("L1_STATIC_PHYSICS", "L2_OBJECT_PERMANENCE", "L2_DYNAMICS_CAUSALITY"):
            dims["物理规律与动态"] = max(20, dims["物理规律与动态"] - penalty)
        elif ev.sub_type in ("L3_CHARACTER_CONTINUITY", "L3_PROP_SPATIAL_JUMP", "L1_ANACHRONISM_PROP"):
            dims["跨镜头连贯性"] = max(20, dims["跨镜头连贯性"] - penalty)
        else:
            dims["局部纹理真实度"] = max(20, dims["局部纹理真实度"] - penalty)

    overall = int(round(sum(dims.values()) / len(dims)))
    return overall, dims


class SpotGoofPipeline:
    def __init__(
        self,
        cfg: SpotGoofConfig,
        exp_mode: str = "exp4_sglang_opt",
        mock: bool = False,
        work_root: str | Path = "outputs/cache",
    ) -> None:
        self.cfg = cfg
        self.exp_mode = exp_mode
        self.mock = mock
        self.work_root = Path(work_root)

    def _make_client(self, context_hint: Dict[str, Any]) -> SGLangAsyncClient:
        if self.mock:
            return MockVLMClient(self.cfg.backend, context_hint=context_hint)
        return SGLangAsyncClient(self.cfg.backend)

    async def analyze_video(self, video_path: str | Path) -> DetectionReport:
        t_total_start = time.perf_counter()
        meta = probe_video(video_path)

        # ------------------------------------------------------------------
        # Exp-0: Direct VLM Single-Pass Baseline
        # ------------------------------------------------------------------
        if not self.cfg.agent.enable_specialists:
            wd = self.work_root / self.exp_mode / meta.video_id
            t0 = time.perf_counter()
            frames = extract_uniform_keyframes(
                meta,
                num_frames=self.cfg.preprocess.baseline_keyframes,
                out_dir=wd / "baseline_frames",
                max_side=self.cfg.preprocess.max_image_side,
                prefix="base",
            )
            prep_sec = round(time.perf_counter() - t0, 3)
            prefix = SharedVisualPrefix.from_frames(SHARED_SYSTEM_PROMPT, frames)
            inst = build_exp0_baseline_instruction(meta.duration_sec, prefix.frame_timestamps)
            messages = prefix.build_messages(inst, align_prefix=False)

            client = self._make_client({"duration_sec": meta.duration_sec})
            resp = await client.chat_json(
                stage_name="exp0_baseline",
                messages=messages,
                json_schema=DIRECT_BASELINE_SCHEMA,
                prefix_aligned=False,
            )
            events: List[GoofEvent] = []
            for raw in resp.parsed.get("goof_events", []) or []:
                ev = _normalize_raw_event(raw, meta.duration_sec, "exp0_baseline")
                if ev and ev.confidence >= self.cfg.agent.min_confidence_threshold:
                    events.append(ev)

            overall, dims = _compute_health_scores(events)
            metrics = client.summarize_metrics()
            metrics["stage0_preprocess_sec"] = prep_sec
            metrics["e2e_latency_sec"] = round(time.perf_counter() - t_total_start, 3)
            metrics["mock_mode"] = self.mock

            return DetectionReport(
                video_id=meta.video_id,
                video_path=meta.video_path,
                duration_sec=meta.duration_sec,
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                exp_mode=self.exp_mode,
                model_name=self.cfg.backend.model_name,
                has_goof=bool(events),
                overall_score_100=overall,
                dimension_scores=dims,
                goof_events=events,
                entity_ledger=[],
                metrics=metrics,
            )

        # ------------------------------------------------------------------
        # Stage 0: CPU Visual Priors (Shots + Frame-diff Spikes + Global Frames)
        # ------------------------------------------------------------------
        bundle: Stage0Bundle = run_stage0(
            video_path=video_path,
            work_dir=self.work_root / self.exp_mode,
            num_global_frames=self.cfg.preprocess.global_keyframes,
            max_image_side=self.cfg.preprocess.max_image_side,
            scene_threshold=self.cfg.preprocess.scene_threshold,
            top_k_anomaly_windows=self.cfg.preprocess.top_k_anomaly_windows,
            anomaly_window_sec=self.cfg.preprocess.anomaly_window_sec,
        )

        context_hint: Dict[str, Any] = {
            "duration_sec": meta.duration_sec,
            "anomaly_windows": [
                {"t_start": w.t_start, "t_end": w.t_end} for w in bundle.anomaly_windows
            ],
        }
        client = self._make_client(context_hint)

        # Shared prefix for SGLang RadixAttention KV-cache reuse
        shared_prefix = SharedVisualPrefix.from_frames(
            SHARED_SYSTEM_PROMPT, bundle.global_frames
        )
        align = self.cfg.backend.enable_radix_prefix_alignment

        # ------------------------------------------------------------------
        # Stage 1: Global Scout & Cross-Shot Entity Ledger
        # ------------------------------------------------------------------
        stage1_inst = build_stage1_scout_instruction(
            duration_sec=meta.duration_sec,
            frame_timestamps=shared_prefix.frame_timestamps,
            shot_summaries=[s.__dict__ for s in bundle.shots],
            motion_anomaly_windows=[w.__dict__ for w in bundle.anomaly_windows],
        )
        s1_resp = await client.chat_json(
            stage_name="stage1_scout",
            messages=shared_prefix.build_messages(stage1_inst, align_prefix=align),
            json_schema=ENTITY_LEDGER_SCHEMA,
            prefix_aligned=align,
        )
        entity_ledger = s1_resp.parsed.get("entity_ledger", []) or []
        suspect_windows = s1_resp.parsed.get("suspect_windows", []) or []

        # Merge CPU prior windows if Stage 1 did not nominate enough
        if not suspect_windows:
            for w in bundle.anomaly_windows[:2]:
                suspect_windows.append(
                    {
                        "t_start": w.t_start,
                        "t_end": w.t_end,
                        "roi_bbox_1000": [200, 220, 800, 820],
                        "reason": w.reason,
                        "suspected_level": "L2",
                    }
                )

        # ------------------------------------------------------------------
        # Stage 2: Parallel Specialists Fan-out (Continuous Batching)
        # ------------------------------------------------------------------
        tasks = []

        # Specialist A1/A2/A3: Global-frame specialists sharing the EXACT same RadixAttention visual prefix
        spec_a1_inst = build_stage2_cross_shot_instruction(entity_ledger, meta.duration_sec)
        spec_a2_inst = build_stage2_global_plausibility_instruction(meta.duration_sec)
        spec_a3_inst = build_stage2_global_physics_instruction(meta.duration_sec)
        tasks.extend(
            [
                client.chat_json(
                    stage_name="stage2_cross_shot",
                    messages=shared_prefix.build_messages(spec_a1_inst, align_prefix=align),
                    json_schema=SPECIALIST_FINDINGS_SCHEMA,
                    prefix_aligned=align,
                ),
                client.chat_json(
                    stage_name="stage2_global_plausibility",
                    messages=shared_prefix.build_messages(spec_a2_inst, align_prefix=align),
                    json_schema=SPECIALIST_FINDINGS_SCHEMA,
                    prefix_aligned=align,
                ),
                client.chat_json(
                    stage_name="stage2_global_physics",
                    messages=shared_prefix.build_messages(spec_a3_inst, align_prefix=align),
                    json_schema=SPECIALIST_FINDINGS_SCHEMA,
                    prefix_aligned=align,
                ),
            ]
        )

        # Specialist B: Temporal Contact-Sheet Zoom (16-24fps / dense grid)
        if self.cfg.agent.enable_temporal_zoom:
            for idx, sw in enumerate(suspect_windows[: self.cfg.preprocess.top_k_anomaly_windows]):
                t_s, t_e, _ = clamp_time_range(sw.get("t_start"), sw.get("t_end"), meta.duration_sec)
                sheet_path = Path(bundle.work_dir) / "contact_sheets" / f"win_{idx}_{t_s:.2f}_{t_e:.2f}.jpg"
                build_contact_sheet(
                    meta=meta,
                    t_start=t_s,
                    t_end=t_e,
                    out_path=sheet_path,
                    grid=self.cfg.preprocess.contact_sheet_grid,
                )
                cols, rows = self.cfg.preprocess.contact_sheet_grid
                inst_b = build_stage2_temporal_zoom_instruction(
                    window_index=idx,
                    t_start=t_s,
                    t_end=t_e,
                    grid_rows=rows,
                    grid_cols=cols,
                    reason=str(sw.get("reason", "疑似时序异常")),
                )
                msg_b = build_image_messages(
                    SHARED_SYSTEM_PROMPT,
                    [(f"[可疑窗口 #{idx+1} 时序加密宫格图 {t_s:.2f}s–{t_e:.2f}s]", str(sheet_path))],
                    inst_b,
                )
                tasks.append(
                    client.chat_json(
                        stage_name=f"stage2_temporal_zoom_{idx}",
                        messages=msg_b,
                        json_schema=SPECIALIST_FINDINGS_SCHEMA,
                        prefix_aligned=False,
                    )
                )

        # Specialist C: Spatial Full-Resolution ROI Zoom
        if self.cfg.agent.enable_spatial_roi_zoom:
            for idx, sw in enumerate(suspect_windows[: self.cfg.preprocess.top_k_anomaly_windows]):
                t_s, t_e, mid = clamp_time_range(sw.get("t_start"), sw.get("t_end"), meta.duration_sec)
                roi_box = clamp_bbox_1000(sw.get("roi_bbox_1000"))
                full_frame_path = Path(bundle.work_dir) / "roi_crops" / f"full_{idx}_{mid:.2f}s.jpg"
                roi_crop_path = Path(bundle.work_dir) / "roi_crops" / f"roi_{idx}_{mid:.2f}s.jpg"
                extract_frame_at(meta.video_path, mid, full_frame_path, max_side=self.cfg.preprocess.max_image_side)
                build_roi_zoom_crop(
                    meta=meta,
                    timestamp_sec=mid,
                    bbox_1000=roi_box,
                    out_path=roi_crop_path,
                    zoom_scale=self.cfg.preprocess.roi_zoom_scale,
                )
                inst_c = build_stage2_spatial_roi_instruction(
                    roi_index=idx,
                    keyframe_sec=mid,
                    roi_bbox_1000=roi_box,
                    reason=str(sw.get("reason", "疑似局部几何畸变")),
                )
                msg_c = build_image_messages(
                    SHARED_SYSTEM_PROMPT,
                    [
                        (f"[原帧全图 t={mid:.2f}s]", str(full_frame_path)),
                        (f"[ROI 局部放大图 bbox_1000={roi_box}]", str(roi_crop_path)),
                    ],
                    inst_c,
                )
                tasks.append(
                    client.chat_json(
                        stage_name=f"stage2_spatial_roi_{idx}",
                        messages=msg_c,
                        json_schema=SPECIALIST_FINDINGS_SCHEMA,
                        prefix_aligned=False,
                    )
                )

        spec_responses = await asyncio.gather(*tasks)
        raw_candidates: List[GoofEvent] = []
        for resp in spec_responses:
            role = resp.stats.stage_name
            for f_raw in resp.parsed.get("findings", []) or []:
                ev = _normalize_raw_event(f_raw, meta.duration_sec, role)
                if ev:
                    raw_candidates.append(ev)

        candidates = _merge_candidates(raw_candidates, iou_thr=self.cfg.agent.merge_iou_temporal)

        # ------------------------------------------------------------------
        # Stage 3: Adversarial Critic (Defense-Attorney False-Positive Filter)
        # ------------------------------------------------------------------
        final_events: List[GoofEvent] = []
        if candidates and self.cfg.agent.enable_adversarial_critic:
            cand_payload = [
                {
                    "candidate_index": idx,
                    "t_start": c.t_start,
                    "t_end": c.t_end,
                    "keyframe_sec": c.keyframe_sec,
                    "bbox_1000": c.bbox_1000,
                    "level": c.level,
                    "sub_type": c.sub_type,
                    "confidence": c.confidence,
                    "description": c.description,
                    "sarcastic_comment": c.sarcastic_comment,
                }
                for idx, c in enumerate(candidates)
            ]
            context_hint["critic_candidates"] = cand_payload

            evidence_imgs: List[tuple[str, str]] = []
            for idx, c in enumerate(candidates[:4]):
                ev_full = Path(bundle.work_dir) / "critic" / f"cand_{idx}_full.jpg"
                ev_roi = Path(bundle.work_dir) / "critic" / f"cand_{idx}_roi.jpg"
                extract_frame_at(meta.video_path, c.keyframe_sec, ev_full, max_side=self.cfg.preprocess.max_image_side)
                build_roi_zoom_crop(meta, c.keyframe_sec, c.bbox_1000, ev_roi, zoom_scale=self.cfg.preprocess.roi_zoom_scale)
                evidence_imgs.append((f"[候选 #{idx} 原帧 t={c.keyframe_sec:.2f}s]", str(ev_full)))
                evidence_imgs.append((f"[候选 #{idx} 局部放大 bbox={c.bbox_1000}]", str(ev_roi)))

            critic_inst = build_stage3_critic_instruction(cand_payload, meta.duration_sec)
            critic_msg = build_image_messages(SHARED_SYSTEM_PROMPT, evidence_imgs, critic_inst)
            critic_resp = await client.chat_json(
                stage_name="stage3_critic",
                messages=critic_msg,
                json_schema=CRITIC_VERDICT_SCHEMA,
                prefix_aligned=False,
            )

            verdicts_by_idx = {
                int(v.get("candidate_index", -1)): v
                for v in (critic_resp.parsed.get("verdicts", []) or [])
            }
            for idx, c in enumerate(candidates):
                v = verdicts_by_idx.get(idx)
                if v is None:
                    continue
                if not bool(v.get("keep", False)):
                    continue
                cal_conf = max(0.0, min(1.0, float(v.get("calibrated_confidence", c.confidence))))
                if cal_conf < self.cfg.agent.min_confidence_threshold:
                    continue
                c.confidence = round(cal_conf, 3)
                c.bbox_1000 = clamp_bbox_1000(v.get("refined_bbox_1000", c.bbox_1000))
                c.defense_hypothesis = str(v.get("defense_hypothesis", ""))
                c.rebuttal = str(v.get("rebuttal", ""))
                if v.get("final_description"):
                    c.description = str(v["final_description"])
                if v.get("final_sarcastic_comment"):
                    c.sarcastic_comment = str(v["final_sarcastic_comment"])
                final_events.append(c)
        else:
            final_events = [
                c for c in candidates if c.confidence >= self.cfg.agent.min_confidence_threshold
            ]

        overall, dims = _compute_health_scores(final_events)
        metrics = client.summarize_metrics()
        metrics["stage0_preprocess_sec"] = bundle.preprocess_sec
        metrics["num_shots"] = len(bundle.shots)
        metrics["num_candidates_before_critic"] = len(candidates)
        metrics["num_events_after_critic"] = len(final_events)
        metrics["e2e_latency_sec"] = round(time.perf_counter() - t_total_start, 3)
        metrics["mock_mode"] = self.mock

        return DetectionReport(
            video_id=meta.video_id,
            video_path=meta.video_path,
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            exp_mode=self.exp_mode,
            model_name=self.cfg.backend.model_name,
            has_goof=bool(final_events),
            overall_score_100=overall,
            dimension_scores=dims,
            goof_events=final_events,
            entity_ledger=entity_ledger,
            metrics=metrics,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpotGoof-Agent on a single video.")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument(
        "--config",
        default="configs/model_local_dev.yaml",
        help="Path to YAML config (use configs/model_sglang_w7900d.yaml on W7900D)",
    )
    parser.add_argument(
        "--exp",
        default="exp4_sglang_opt",
        help="Ablation preset: exp0_baseline | exp1_specialists | exp2_zoom | exp3_full_agent | exp4_sglang_opt",
    )
    parser.add_argument("--mock", action="store_true", help="Run with zero-GPU mock VLM client")
    parser.add_argument("--out", default="outputs/report.json", help="Output report JSON path")
    parser.add_argument("--visualize", action="store_true", help="Also render annotated video and report card")
    args = parser.parse_args()

    cfg = load_config(args.config, exp_preset=args.exp)
    pipe = SpotGoofPipeline(cfg, exp_mode=args.exp, mock=args.mock)
    report = asyncio.run(pipe.analyze_video(args.video))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SpotGoof] Report saved to {out_path}")
    print(
        f"[SpotGoof] has_goof={report.has_goof} | events={len(report.goof_events)} | "
        f"e2e={report.metrics.get('e2e_latency_sec')}s | "
        f"cache_hit={report.metrics.get('cache_hit_rate', 0.0)*100:.1f}%"
    )

    if args.visualize:
        from spotgoof.visualizer import render_annotated_video, render_report_card_html

        vis_dir = out_path.parent / f"{report.video_id}_vis"
        vis_dir.mkdir(parents=True, exist_ok=True)
        vid_out = render_annotated_video(report, vis_dir / f"{report.video_id}_annotated.mp4")
        card_out = render_report_card_html(report, vis_dir / f"{report.video_id}_xhs_card.html")
        print(f"[SpotGoof] Annotated video: {vid_out}")
        print(f"[SpotGoof] XHS 3:4 Report Card: {card_out}")


if __name__ == "__main__":
    main()

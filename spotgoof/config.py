"""Configuration loader with environment overrides and ablation presets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


@dataclass
class BackendConfig:
    mode: str = "openai_compatible"
    base_url: str = "http://127.0.0.1:30000/v1"
    api_key: str = "EMPTY"
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    timeout_sec: int = 120
    max_concurrency: int = 6
    temperature: float = 0.1
    max_tokens: int = 1536
    use_json_schema: bool = True
    enable_radix_prefix_alignment: bool = True


@dataclass
class PreprocessConfig:
    global_keyframes: int = 10
    baseline_keyframes: int = 16
    max_image_side: int = 768
    scene_threshold: float = 0.32
    top_k_anomaly_windows: int = 3
    anomaly_window_sec: float = 1.5
    contact_sheet_fps: int = 8
    contact_sheet_grid: Tuple[int, int] = (3, 3)
    roi_zoom_scale: float = 2.0


@dataclass
class AgentConfig:
    enable_specialists: bool = True
    enable_temporal_zoom: bool = True
    enable_spatial_roi_zoom: bool = True
    enable_adversarial_critic: bool = True
    min_confidence_threshold: float = 0.55
    merge_iou_temporal: float = 0.35


@dataclass
class SpotGoofConfig:
    backend: BackendConfig = field(default_factory=BackendConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


ABLATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "exp0_baseline": {
        "description": "单模型 Direct VLM 基线（均匀抽帧 + 单次 Prompt 输出）",
        "agent": {
            "enable_specialists": False,
            "enable_temporal_zoom": False,
            "enable_spatial_roi_zoom": False,
            "enable_adversarial_critic": False,
        },
        "backend": {
            "enable_radix_prefix_alignment": False,
            "max_concurrency": 1,
        },
    },
    "exp1_specialists": {
        "description": "Exp-1: 拆分为多专职探员（无时空变焦、无对抗裁判）",
        "agent": {
            "enable_specialists": True,
            "enable_temporal_zoom": False,
            "enable_spatial_roi_zoom": False,
            "enable_adversarial_critic": False,
        },
        "backend": {
            "enable_radix_prefix_alignment": False,
            "max_concurrency": 1,
        },
    },
    "exp2_zoom": {
        "description": "Exp-2: 专职探员 + Stage 0 视觉先验 + 时空宫格加密 + 高清 ROI 裁剪",
        "agent": {
            "enable_specialists": True,
            "enable_temporal_zoom": True,
            "enable_spatial_roi_zoom": True,
            "enable_adversarial_critic": False,
        },
        "backend": {
            "enable_radix_prefix_alignment": False,
            "max_concurrency": 1,
        },
    },
    "exp3_full_agent": {
        "description": "Exp-3: 完整 SpotGoof-Agent（含反事实对抗质检裁判，串行对比基线）",
        "agent": {
            "enable_specialists": True,
            "enable_temporal_zoom": True,
            "enable_spatial_roi_zoom": True,
            "enable_adversarial_critic": True,
        },
        "backend": {
            "enable_radix_prefix_alignment": False,
            "max_concurrency": 1,
        },
    },
    "exp4_sglang_opt": {
        "description": "Exp-4: 完整 SpotGoof-Agent + SGLang RadixAttention 前缀对齐 + 并发扇出 + XGrammar",
        "agent": {
            "enable_specialists": True,
            "enable_temporal_zoom": True,
            "enable_spatial_roi_zoom": True,
            "enable_adversarial_critic": True,
        },
        "backend": {
            "enable_radix_prefix_alignment": True,
            "use_json_schema": True,
            "max_concurrency": 6,
        },
    },
}


def load_config(
    config_path: str | Path | None = None,
    exp_preset: str | None = None,
) -> SpotGoofConfig:
    raw: Dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

    backend_raw = dict(raw.get("backend", {}))
    preprocess_raw = dict(raw.get("preprocess", {}))
    agent_raw = dict(raw.get("agent", {}))

    if "contact_sheet_grid" in preprocess_raw:
        grid = preprocess_raw["contact_sheet_grid"]
        preprocess_raw["contact_sheet_grid"] = (int(grid[0]), int(grid[1]))

    if exp_preset:
        if exp_preset not in ABLATION_PRESETS:
            raise ValueError(
                f"Unknown exp_preset={exp_preset!r}. Available: {list(ABLATION_PRESETS)}"
            )
        preset = ABLATION_PRESETS[exp_preset]
        backend_raw.update(preset.get("backend", {}))
        agent_raw.update(preset.get("agent", {}))

    # Environment variable overrides for flexible switching between local dev & W7900D
    if os.getenv("SPOTGOOF_BASE_URL"):
        backend_raw["base_url"] = os.environ["SPOTGOOF_BASE_URL"]
    if os.getenv("SPOTGOOF_API_KEY"):
        backend_raw["api_key"] = os.environ["SPOTGOOF_API_KEY"]
    if os.getenv("SPOTGOOF_MODEL"):
        backend_raw["model_name"] = os.environ["SPOTGOOF_MODEL"]

    return SpotGoofConfig(
        backend=BackendConfig(**backend_raw),
        preprocess=PreprocessConfig(**preprocess_raw),
        agent=AgentConfig(**agent_raw),
    )


def list_ablation_presets() -> List[Tuple[str, str]]:
    return [(k, v["description"]) for k, v in ABLATION_PRESETS.items()]

"""Unified data contracts and XGrammar JSON Schemas for SpotGoof-Agent."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


GOOF_LEVELS = ["L1", "L2", "L3", "L4"]

GOOF_SUBTYPES = [
    "L1_ANATOMY",
    "L1_STATIC_PHYSICS",
    "L1_ANACHRONISM_PROP",
    "L2_OBJECT_PERMANENCE",
    "L2_DYNAMICS_CAUSALITY",
    "L2_LOCAL_FLICKER",
    "L3_CHARACTER_CONTINUITY",
    "L3_PROP_SPATIAL_JUMP",
    "L4_LIP_SYNC",
]


def clamp_bbox_1000(bbox: Optional[List[Any]]) -> List[int]:
    """Normalize and clamp a bounding box to integer [x1, y1, x2, y2] in [0, 1000]."""
    if not bbox or len(bbox) != 4:
        return [200, 200, 800, 800]
    vals: List[float] = []
    for v in bbox:
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            vals.append(500.0)
    # Handle [0, 1] normalized coordinates gracefully if model emits floats <= 1.0
    if max(vals) <= 1.0 and min(vals) >= 0.0 and (vals[2] - vals[0] > 0.01):
        vals = [v * 1000.0 for v in vals]
    x1, y1, x2, y2 = [max(0, min(1000, int(round(v)))) for v in vals]
    if x2 <= x1:
        x2 = min(1000, x1 + 60)
    if y2 <= y1:
        y2 = min(1000, y1 + 60)
    return [x1, y1, x2, y2]


def clamp_time_range(
    t_start: Any, t_end: Any, duration: float
) -> Tuple[float, float, float]:
    """Clamp [t_start, t_end] into [0, duration] and return (t_start, t_end, keyframe_sec)."""
    try:
        s = float(t_start)
    except (TypeError, ValueError):
        s = 0.0
    try:
        e = float(t_end)
    except (TypeError, ValueError):
        e = min(duration, s + 1.0)
    s = max(0.0, min(duration, s))
    e = max(s, min(duration, e))
    if e - s < 0.2 and duration > 0.2:
        e = min(duration, s + 0.5)
    mid = round((s + e) / 2.0, 2)
    return round(s, 2), round(e, 2), mid


@dataclass
class GoofEvent:
    t_start: float
    t_end: float
    keyframe_sec: float
    bbox_1000: List[int]
    level: str
    sub_type: str
    confidence: float
    description: str
    sarcastic_comment: str = ""
    evidence_stage: str = "agent"
    defense_hypothesis: str = ""
    rebuttal: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionReport:
    video_id: str
    video_path: str
    duration_sec: float
    width: int
    height: int
    fps: float
    exp_mode: str
    model_name: str
    has_goof: bool
    overall_score_100: int
    dimension_scores: Dict[str, int]
    goof_events: List[GoofEvent] = field(default_factory=list)
    entity_ledger: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["goof_events"] = [e.to_dict() for e in self.goof_events]
        return data


# ==============================================================================
# Strict JSON Schemas for SGLang XGrammar (`response_format={"type": "json_schema"}`)
# ==============================================================================

GOOF_EVENT_ITEM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "t_start": {"type": "number"},
        "t_end": {"type": "number"},
        "keyframe_sec": {"type": "number"},
        "bbox_1000": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 4,
            "maxItems": 4,
        },
        "level": {"type": "string", "enum": GOOF_LEVELS},
        "sub_type": {"type": "string", "enum": GOOF_SUBTYPES},
        "confidence": {"type": "number"},
        "description": {"type": "string"},
        "sarcastic_comment": {"type": "string"},
    },
    "required": [
        "t_start",
        "t_end",
        "keyframe_sec",
        "bbox_1000",
        "level",
        "sub_type",
        "confidence",
        "description",
        "sarcastic_comment",
    ],
    "additionalProperties": False,
}

DIRECT_BASELINE_SCHEMA: Dict[str, Any] = {
    "name": "spotgoof_direct_baseline",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "has_goof": {"type": "boolean"},
            "goof_events": {"type": "array", "items": GOOF_EVENT_ITEM_SCHEMA},
        },
        "required": ["has_goof", "goof_events"],
        "additionalProperties": False,
    },
}

ENTITY_LEDGER_SCHEMA: Dict[str, Any] = {
    "name": "spotgoof_stage1_scout",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "video_style": {
                "type": "string",
                "enum": ["ai_short_drama", "ai_single_clip", "live_action_film", "anime_cg"],
            },
            "entity_ledger": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "shot_id": {"type": "integer"},
                        "t_sec": {"type": "number"},
                        "characters_and_wardrobe": {"type": "string"},
                        "accessories_and_held_props": {"type": "string"},
                        "scene_background_notes": {"type": "string"},
                    },
                    "required": [
                        "shot_id",
                        "t_sec",
                        "characters_and_wardrobe",
                        "accessories_and_held_props",
                        "scene_background_notes",
                    ],
                    "additionalProperties": False,
                },
            },
            "suspect_windows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "t_start": {"type": "number"},
                        "t_end": {"type": "number"},
                        "roi_bbox_1000": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "reason": {"type": "string"},
                        "suspected_level": {"type": "string", "enum": GOOF_LEVELS},
                    },
                    "required": [
                        "t_start",
                        "t_end",
                        "roi_bbox_1000",
                        "reason",
                        "suspected_level",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["video_style", "entity_ledger", "suspect_windows"],
        "additionalProperties": False,
    },
}

SPECIALIST_FINDINGS_SCHEMA: Dict[str, Any] = {
    "name": "spotgoof_stage2_specialist",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "specialist_role": {"type": "string"},
            "findings": {"type": "array", "items": GOOF_EVENT_ITEM_SCHEMA},
        },
        "required": ["specialist_role", "findings"],
        "additionalProperties": False,
    },
}

CRITIC_VERDICT_SCHEMA: Dict[str, Any] = {
    "name": "spotgoof_stage3_critic",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "candidate_index": {"type": "integer"},
                        "keep": {"type": "boolean"},
                        "calibrated_confidence": {"type": "number"},
                        "refined_bbox_1000": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "defense_hypothesis": {"type": "string"},
                        "rebuttal": {"type": "string"},
                        "final_description": {"type": "string"},
                        "final_sarcastic_comment": {"type": "string"},
                    },
                    "required": [
                        "candidate_index",
                        "keep",
                        "calibrated_confidence",
                        "refined_bbox_1000",
                        "defense_hypothesis",
                        "rebuttal",
                        "final_description",
                        "final_sarcastic_comment",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    },
}


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse JSON output even when a non-XGrammar backend wraps it in markdown fences."""
    cleaned = text.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            parsed = json.loads(cleaned[brace_start : brace_end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {}

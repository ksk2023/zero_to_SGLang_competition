"""Unified offline evaluator for SpotGoof-Agent benchmarks and ablation studies.

Computes:
- Video-level: Accuracy, Precision, Recall, F1, FPR (false positive rate on clean videos)
- Temporal localization: Mean best tIoU, Recall@tIoU>=0.3, Recall@tIoU>=0.5
- Spatial localization: Mean best Box IoU (normalized 0-1000), Pointing Game Accuracy
- System efficiency: Mean E2E latency (s/video), RadixAttention cache hit rate
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def compute_tiou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(1e-6, max(a[1], b[1]) - min(a[0], b[0]))
    return inter / union


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


def center_inside(pred_box: Sequence[float], gt_box: Sequence[float]) -> bool:
    cx = (float(pred_box[0]) + float(pred_box[2])) / 2.0
    cy = (float(pred_box[1]) + float(pred_box[3])) / 2.0
    return float(gt_box[0]) <= cx <= float(gt_box[2]) and float(gt_box[1]) <= cy <= float(gt_box[3])


@dataclass
class EvalSummary:
    exp_mode: str
    num_videos: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    mean_tiou: float
    recall_tiou_03: float
    recall_tiou_05: float
    mean_box_iou: float
    pointing_acc: float
    mean_latency_sec: float
    mean_cache_hit_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_predictions(
    gt_samples: List[Dict[str, Any]],
    pred_by_id: Dict[str, Dict[str, Any]],
    exp_mode: str,
) -> EvalSummary:
    tp = fp = tn = fn = 0
    best_tious: List[float] = []
    best_bious: List[float] = []
    pointing_hits: List[int] = []
    latencies: List[float] = []
    cache_hits: List[float] = []

    evaluated = 0
    for gt in gt_samples:
        vid = gt["video_id"]
        if vid not in pred_by_id:
            continue
        evaluated += 1
        pred = pred_by_id[vid]
        gt_has = bool(gt.get("has_goof", False))
        pred_has = bool(pred.get("has_goof", False))

        if gt_has and pred_has:
            tp += 1
        elif (not gt_has) and pred_has:
            fp += 1
        elif (not gt_has) and (not pred_has):
            tn += 1
        else:
            fn += 1

        metrics = pred.get("metrics") or {}
        if "e2e_latency_sec" in metrics:
            latencies.append(float(metrics["e2e_latency_sec"]))
        if "cache_hit_rate" in metrics:
            cache_hits.append(float(metrics["cache_hit_rate"]))

        gt_events = gt.get("goof_events") or []
        pred_events = pred.get("goof_events") or []
        if gt_has and gt_events:
            for ge in gt_events:
                gt_t = (float(ge["t_start"]), float(ge["t_end"]))
                gt_box = ge.get("bbox_1000")
                if not pred_events:
                    best_tious.append(0.0)
                    if gt_box:
                        best_bious.append(0.0)
                        pointing_hits.append(0)
                    continue

                tious = [
                    compute_tiou((float(pe["t_start"]), float(pe["t_end"])), gt_t)
                    for pe in pred_events
                ]
                best_idx = max(range(len(tious)), key=lambda i: tious[i])
                best_tious.append(tious[best_idx])

                if gt_box:
                    bious = [
                        compute_box_iou(pe.get("bbox_1000", [0, 0, 0, 0]), gt_box)
                        for pe in pred_events
                    ]
                    best_bious.append(max(bious))
                    hit = any(
                        center_inside(pe.get("bbox_1000", [0, 0, 0, 0]), gt_box)
                        for pe in pred_events
                    )
                    pointing_hits.append(1 if hit else 0)

    n = max(1, evaluated)
    acc = (tp + tn) / n
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0

    m_tiou = sum(best_tious) / len(best_tious) if best_tious else 0.0
    r_tiou_03 = (
        sum(1 for v in best_tious if v >= 0.3) / len(best_tious) if best_tious else 0.0
    )
    r_tiou_05 = (
        sum(1 for v in best_tious if v >= 0.5) / len(best_tious) if best_tious else 0.0
    )
    m_biou = sum(best_bious) / len(best_bious) if best_bious else 0.0
    pt_acc = sum(pointing_hits) / len(pointing_hits) if pointing_hits else 0.0
    m_lat = sum(latencies) / len(latencies) if latencies else 0.0
    m_cache = sum(cache_hits) / len(cache_hits) if cache_hits else 0.0

    return EvalSummary(
        exp_mode=exp_mode,
        num_videos=evaluated,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        fpr=round(fpr, 4),
        mean_tiou=round(m_tiou, 4),
        recall_tiou_03=round(r_tiou_03, 4),
        recall_tiou_05=round(r_tiou_05, 4),
        mean_box_iou=round(m_biou, 4),
        pointing_acc=round(pt_acc, 4),
        mean_latency_sec=round(m_lat, 3),
        mean_cache_hit_rate=round(m_cache, 4),
    )


def format_ablation_markdown(summaries: List[EvalSummary], dataset_name: str) -> str:
    lines = [
        f"# SpotGoof-Agent 消融实验评测报告（{dataset_name}）",
        "",
        "| 实验组别 | 样本数 | Acc ↑ | F1 ↑ | FPR ↓ | Mean tIoU ↑ | R@tIoU≥0.3 ↑ | Box IoU ↑ | Pointing ↑ | 平均耗时 (s) ↓ | Radix 缓存命中 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.exp_mode}` | {s.num_videos} | {s.accuracy*100:.1f}% | {s.f1*100:.1f}% | "
            f"{s.fpr*100:.1f}% | {s.mean_tiou:.3f} | {s.recall_tiou_03*100:.1f}% | "
            f"{s.mean_box_iou:.3f} | {s.pointing_acc*100:.1f}% | "
            f"{s.mean_latency_sec:.2f}s | {s.mean_cache_hit_rate*100:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def load_ground_truth(gt_path: str | Path) -> tuple[str, List[Dict[str, Any]]]:
    data = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    return str(data.get("dataset_name", Path(gt_path).stem)), list(data.get("samples", []))

#!/usr/bin/env python3
"""Convert BrokenVideos pixel-level .npy masks into lightweight SpotGoof JSON bboxes.

Why: BrokenVideos pixel masks take 300+ GB, whereas the W7900D competition instance
only provides ~300 GB local disk. Run this script offline (on a machine with full masks)
to sample 10-20 videos per generator model and export compact [t_start, t_end, bbox_1000]
ground-truth JSON (< 5 MB) for training-free VLM / Agent localization benchmarks.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def mask_sequence_to_events(
    mask_3d: np.ndarray,
    fps: float = 24.0,
    min_area_ratio: float = 0.002,
    gap_tolerance_frames: int = 4,
) -> List[Dict[str, Any]]:
    """Convert binary mask tensor [T, H, W] into merged [t_start, t_end, bbox_1000] events."""
    if mask_3d.ndim == 4:
        mask_3d = mask_3d.squeeze(-1)
    if mask_3d.ndim != 3:
        raise ValueError(f"Expected 3D mask [T, H, W], got shape={mask_3d.shape}")

    num_frames, h, w = mask_3d.shape
    min_pixels = max(8, int(h * w * min_area_ratio))

    active_frames: List[tuple[int, List[int]]] = []
    for t in range(num_frames):
        ys, xs = np.where(mask_3d[t] > 0)
        if len(xs) < min_pixels:
            continue
        x1 = int(round(xs.min() / max(1, w - 1) * 1000))
        y1 = int(round(ys.min() / max(1, h - 1) * 1000))
        x2 = int(round(xs.max() / max(1, w - 1) * 1000))
        y2 = int(round(ys.max() / max(1, h - 1) * 1000))
        active_frames.append((t, [x1, y1, x2, y2]))

    if not active_frames:
        return []

    # Group contiguous active frames into temporal intervals
    groups: List[List[tuple[int, List[int]]]] = [[active_frames[0]]]
    for item in active_frames[1:]:
        if item[0] - groups[-1][-1][0] <= gap_tolerance_frames:
            groups[-1].append(item)
        else:
            groups.append([item])

    events: List[Dict[str, Any]] = []
    for grp in groups:
        f_start = grp[0][0]
        f_end = grp[-1][0]
        mid_item = grp[len(grp) // 2]
        # Union bbox across group frames for robust spatial GT
        ux1 = min(b[0] for _, b in grp)
        uy1 = min(b[1] for _, b in grp)
        ux2 = max(b[2] for _, b in grp)
        uy2 = max(b[3] for _, b in grp)
        events.append(
            {
                "t_start": round(f_start / fps, 2),
                "t_end": round(max(f_end, f_start + 1) / fps, 2),
                "keyframe_sec": round(mid_item[0] / fps, 2),
                "bbox_1000": [ux1, uy1, ux2, uy2],
                "level": "L2",
                "sub_type": "L2_LOCAL_FLICKER",
                "description": "BrokenVideos 像素掩膜转换的视觉损坏区域真值",
            }
        )
    return events


def infer_model_group(stem: str) -> str:
    return stem.split("_")[0].lower() if "_" in stem else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BrokenVideos .npy masks to SpotGoof JSON.")
    parser.add_argument("--mask-dir", required=True, help="Directory containing .npy mask files")
    parser.add_argument("--video-dir", required=True, help="Directory containing .mp4 video files")
    parser.add_argument("--per-model", type=int, default=20, help="Stratified samples per generator model")
    parser.add_argument("--default-fps", type=float, default=24.0, help="Fallback FPS when not probed")
    parser.add_argument("--out", default="datasets/brokenvideos_subset.json", help="Output JSON path")
    args = parser.parse_args()

    mask_dir = Path(args.mask_dir)
    video_dir = Path(args.video_dir)
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for mp in sorted(mask_dir.rglob("*.npy")):
        grouped[infer_model_group(mp.stem)].append(mp)

    samples: List[Dict[str, Any]] = []
    for model_tag, mask_files in sorted(grouped.items()):
        for mp in mask_files[: args.per_model]:
            vid_candidates = list(video_dir.rglob(f"{mp.stem}.mp4"))
            if not vid_candidates:
                continue
            arr = np.load(mp)
            events = mask_sequence_to_events(arr, fps=args.default_fps)
            samples.append(
                {
                    "video_id": mp.stem,
                    "video_path": str(vid_candidates[0]),
                    "source_type": f"brokenvideos_{model_tag}",
                    "has_goof": bool(events),
                    "goof_events": events,
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": "BrokenVideos-Stratified-Subset",
        "coordinate_system": "normalized_1000_xyxy",
        "num_samples": len(samples),
        "samples": samples,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SpotGoof] Exported {len(samples)} BrokenVideos samples to {out_path}")


if __name__ == "__main__":
    main()

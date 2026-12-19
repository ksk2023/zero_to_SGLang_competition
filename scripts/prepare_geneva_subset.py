#!/usr/bin/env python3
"""Prepare a stratified GeneVA subset (~200-300 videos) in unified SpotGoof JSON format.

Avoids downloading the full 50 GB archive when only a balanced evaluation split is needed.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ANNOTATIONS_URL = "https://geneva-annotations.s3.us-east-1.amazonaws.com/AnnotatedVideos.json"
VIDEOS_BASE_URL = "https://ai-generated-videos-icl.s3.us-east-1.amazonaws.com/"

CATEGORY_TO_SUBTYPE = {
    "Shape, Form, Geometry": ("L1", "L1_ANATOMY"),
    "Motion": ("L2", "L2_OBJECT_PERMANENCE"),
    "Physics": ("L2", "L2_DYNAMICS_CAUSALITY"),
    "Visual Artifacts": ("L2", "L2_LOCAL_FLICKER"),
    "Other": ("L2", "L2_LOCAL_FLICKER"),
}


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dest.write_bytes(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified GeneVA evaluation subset.")
    parser.add_argument(
        "--annotations",
        default="datasets/geneva_subset/AnnotatedVideos.json",
        help="Local AnnotatedVideos.json path (auto-downloaded if missing)",
    )
    parser.add_argument(
        "--video-dir",
        default="datasets/geneva_subset/videos",
        help="Directory to store downloaded subset videos",
    )
    parser.add_argument("--per-category", type=int, default=40, help="Videos per artifact category")
    parser.add_argument("--clean-samples", type=int, default=50, help="Clean negative videos for FPR")
    parser.add_argument("--download-videos", action="store_true", help="Also download selected .mp4 files")
    parser.add_argument("--out", default="datasets/geneva_subset/geneva_subset.json", help="Output JSON")
    args = parser.parse_args()

    anno_path = Path(args.annotations)
    if not anno_path.exists():
        print(f"[GeneVA] Downloading annotations from {ANNOTATIONS_URL} ...")
        download_file(ANNOTATIONS_URL, anno_path)

    annos: List[Dict[str, Any]] = json.loads(anno_path.read_text(encoding="utf-8"))
    by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in annos:
        vid = row.get("videoID")
        if vid:
            by_video[str(vid)].append(row)

    selected_ids: List[str] = []
    seen = set()
    cat_counts: Dict[str, int] = defaultdict(int)
    clean_count = 0

    for vid, rows in by_video.items():
        if vid in seen:
            continue
        # Detect categories present in annotations
        categories = set()
        for r in rows:
            cat = r.get("category") or r.get("artifact_type") or r.get("label") or ""
            if isinstance(cat, list):
                categories.update(str(c) for c in cat)
            elif cat:
                categories.add(str(cat))

        if not categories:
            if clean_count < args.clean_samples:
                selected_ids.append(vid)
                seen.add(vid)
                clean_count += 1
            continue

        for cat in categories:
            if cat in CATEGORY_TO_SUBTYPE and cat_counts[cat] < args.per_category:
                selected_ids.append(vid)
                seen.add(vid)
                cat_counts[cat] += 1
                break

    video_dir = Path(args.video_dir)
    samples: List[Dict[str, Any]] = []
    for vid in selected_ids:
        vpath = video_dir / Path(vid).name
        if args.download_videos and not vpath.exists():
            try:
                download_file(VIDEOS_BASE_URL + vid, vpath)
            except Exception as exc:
                print(f"[WARN] Failed downloading {vid}: {exc}")
                continue

        rows = by_video[vid]
        events: List[Dict[str, Any]] = []
        for r in rows:
            cat = str(r.get("category") or r.get("artifact_type") or "Other")
            if cat not in CATEGORY_TO_SUBTYPE:
                continue
            level, sub_type = CATEGORY_TO_SUBTYPE[cat]
            t_s = float(r.get("start_time", r.get("t_start", 0.0)) or 0.0)
            t_e = float(r.get("end_time", r.get("t_end", t_s + 1.0)) or (t_s + 1.0))
            bbox = r.get("bbox_1000") or r.get("bbox") or [200, 200, 800, 800]
            events.append(
                {
                    "t_start": round(t_s, 2),
                    "t_end": round(max(t_e, t_s + 0.3), 2),
                    "keyframe_sec": round((t_s + t_e) / 2.0, 2),
                    "bbox_1000": bbox,
                    "level": level,
                    "sub_type": sub_type,
                    "description": str(r.get("description") or r.get("text") or cat),
                }
            )

        samples.append(
            {
                "video_id": Path(vid).stem,
                "geneva_video_id": vid,
                "video_path": str(vpath),
                "source_type": "geneva",
                "has_goof": bool(events),
                "goof_events": events,
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "dataset_name": "GeneVA-Stratified-Subset",
                "coordinate_system": "normalized_1000_xyxy",
                "category_counts": dict(cat_counts),
                "clean_samples": clean_count,
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[GeneVA] Prepared {len(samples)} samples -> {out_path}")


if __name__ == "__main__":
    main()

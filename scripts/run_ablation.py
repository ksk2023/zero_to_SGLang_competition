#!/usr/bin/env python3
"""Run Exp-0 through Exp-4 ablation suite and export comparison tables."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spotgoof.config import ABLATION_PRESETS, load_config
from spotgoof.evaluator import (
    EvalSummary,
    evaluate_predictions,
    format_ablation_markdown,
    load_ground_truth,
)
from spotgoof.pipeline import SpotGoofPipeline


async def run_one_exp(
    exp_mode: str,
    config_path: str,
    samples: List[Dict],
    mock: bool,
    out_dir: Path,
) -> EvalSummary:
    cfg = load_config(config_path, exp_preset=exp_mode)
    pipe = SpotGoofPipeline(
        cfg=cfg,
        exp_mode=exp_mode,
        mock=mock,
        work_root=out_dir / "cache",
    )

    pred_by_id: Dict[str, Dict] = {}
    for sample in samples:
        vid_path = Path(sample["video_path"])
        if not vid_path.is_absolute():
            vid_path = REPO_ROOT / vid_path
        if not vid_path.exists():
            print(f"[WARN] Skip missing video: {vid_path}")
            continue
        report = await pipe.analyze_video(vid_path)
        pred_by_id[sample["video_id"]] = report.to_dict()

    exp_pred_file = out_dir / f"preds_{exp_mode}.json"
    exp_pred_file.write_text(
        json.dumps(pred_by_id, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return evaluate_predictions(samples, pred_by_id, exp_mode=exp_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpotGoof-Agent ablation benchmark.")
    parser.add_argument(
        "--dataset",
        default="datasets/mini_gold_sample.json",
        help="Path to unified ground-truth JSON dataset",
    )
    parser.add_argument(
        "--config",
        default="configs/model_local_dev.yaml",
        help="YAML config file (use configs/model_sglang_w7900d.yaml on W7900D)",
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=list(ABLATION_PRESETS.keys()),
        help="Subset of experiments to run",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of videos (0=all)")
    parser.add_argument("--mock", action="store_true", help="Zero-GPU dry-run mode")
    parser.add_argument("--out-dir", default="outputs/ablation", help="Output directory")
    args = parser.parse_args()

    dataset_name, samples = load_ground_truth(REPO_ROOT / args.dataset if not Path(args.dataset).is_absolute() else args.dataset)
    if args.limit > 0:
        samples = samples[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: List[EvalSummary] = []
    for exp_mode in args.exps:
        print(f"=== Running {exp_mode} on {len(samples)} videos (mock={args.mock}) ===")
        summary = asyncio.run(
            run_one_exp(exp_mode, args.config, samples, args.mock, out_dir)
        )
        summaries.append(summary)
        print(
            f"  -> F1={summary.f1*100:.1f}% | FPR={summary.fpr*100:.1f}% | "
            f"tIoU={summary.mean_tiou:.3f} | BoxIoU={summary.mean_box_iou:.3f} | "
            f"Lat={summary.mean_latency_sec:.2f}s | CacheHit={summary.mean_cache_hit_rate*100:.1f}%"
        )

    md_text = format_ablation_markdown(summaries, dataset_name=dataset_name)
    (out_dir / "ablation_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "ablation_results.json").write_text(
        json.dumps([s.to_dict() for s in summaries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + md_text)
    print(f"[SpotGoof] Saved summary to {out_dir / 'ablation_summary.md'}")


if __name__ == "__main__":
    main()

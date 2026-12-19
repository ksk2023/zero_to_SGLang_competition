#!/usr/bin/env python3
"""Aggregate multi-run sglang.bench_serving outputs & sgl-eval gates into a Markdown report."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def _parse_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def _extract_conc_from_name(name: str) -> int:
    m = re.search(r"c(\d+)", name)
    return int(m.group(1)) if m else 0


def _pick(rec: Dict[str, Any], keys: List[str], default: float = 0.0) -> float:
    for k in keys:
        if k in rec and rec[k] is not None:
            try:
                return float(rec[k])
            except (TypeError, ValueError):
                pass
    return default


def collect_runs(bench_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not bench_root.exists():
        return rows

    for tag_dir in sorted(p for p in bench_root.iterdir() if p.is_dir()):
        tag = tag_dir.name
        acc_gate: Optional[Dict[str, Any]] = None
        acc_file = tag_dir / "accuracy_gate.json"
        if acc_file.exists():
            acc_gate = json.loads(acc_file.read_text(encoding="utf-8"))

        for jf in sorted(tag_dir.glob("*.jsonl"), key=lambda x: _extract_conc_from_name(x.name)):
            recs = _parse_jsonl_records(jf)
            if not recs:
                continue
            rec = recs[-1]
            conc = int(_pick(rec, ["max_concurrency", "concurrency"], _extract_conc_from_name(jf.name)))
            out_tps = _pick(rec, ["output_throughput", "output_tok_s", "output_tokens_per_sec"])
            tot_tps = _pick(rec, ["total_throughput", "total_tok_s", "total_tokens_per_sec"])
            req_s = _pick(rec, ["request_throughput", "req_s"])
            ttft_ms = _pick(rec, ["mean_ttft_ms", "median_ttft_ms", "ttft_ms"])
            tpot_ms = _pick(rec, ["mean_tpot_ms", "median_tpot_ms", "tpot_ms"])
            itl_ms = _pick(rec, ["mean_itl_ms", "median_itl_ms", "itl_ms"])
            rows.append(
                {
                    "tag": tag,
                    "concurrency": conc,
                    "output_tps": round(out_tps, 2),
                    "total_tps": round(tot_tps, 2),
                    "req_s": round(req_s, 3),
                    "ttft_ms": round(ttft_ms, 2),
                    "tpot_ms": round(tpot_ms, 2),
                    "itl_ms": round(itl_ms, 2),
                    "acc_score": acc_gate.get("candidate_score_100") if acc_gate else None,
                    "acc_drop": acc_gate.get("drop_points") if acc_gate else None,
                    "acc_status": acc_gate.get("status") if acc_gate else "PENDING",
                }
            )
    return rows


def render_markdown(rows: List[Dict[str, Any]], baseline_tag: str = "baseline") -> str:
    base_by_conc = {
        r["concurrency"]: r for r in rows if r["tag"] == baseline_tag
    }
    lines = [
        "# Track 2（方向二）Qwen4-35B Q4 on AMD W7900D 推理优化对比表",
        "",
        "| 优化版本 (`TAG`) | 并发 `C` | Output tok/s ↑ | 相对基线加速比 | TTFT (ms) ↓ | TPOT (ms) ↓ | ITL (ms) ↓ | `sgl-eval` 精度 / 掉点 | 精度守门 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        base = base_by_conc.get(r["concurrency"])
        if base and base["output_tps"] > 0:
            speedup = f"{r['output_tps'] / base['output_tps']:.2f}x"
        else:
            speedup = "1.00x" if r["tag"] == baseline_tag else "N/A"
        acc_str = (
            f"{r['acc_score']:.2f} ({r['acc_drop']:+.2f})"
            if r["acc_score"] is not None and r["acc_drop"] is not None
            else "待测"
        )
        lines.append(
            f"| `{r['tag']}` | {r['concurrency']} | {r['output_tps']:.1f} | **{speedup}** | "
            f"{r['ttft_ms']:.1f} | {r['tpot_ms']:.2f} | {r['itl_ms']:.2f} | {acc_str} | `{r['acc_status']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Track 2 bench_serving + sgl-eval runs.")
    parser.add_argument("--bench-root", default="outputs/track2/bench", help="Root dir of bench tags")
    parser.add_argument("--baseline-tag", default="baseline", help="Tag used as 1.00x baseline")
    parser.add_argument("--out-md", default="outputs/track2/track2_summary.md", help="Output markdown path")
    args = parser.parse_args()

    rows = collect_runs(Path(args.bench_root))
    md = render_markdown(rows, baseline_tag=args.baseline_tag)
    out_p = Path(args.out_md)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(md, encoding="utf-8")
    print(md)
    print(f"[Track2] Summary written to {out_p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Track 2 (方向二) Accuracy Gatekeeper for sgl-eval (1000-question benchmark).

Enforces the official hackathon accuracy penalty thresholds on Qwen4-35B Q4:
  - Drop <= 1.0 pt : PASS (SAFE)      -> Safe to keep optimization
  - 1.0 < Drop <= 2.0 : WARN (RISK)   -> Close to penalty cliff, verify variance
  - 2.0 < Drop <= 5.0 : FAIL (-50%)   -> Official 50% score penalty (exit 2)
  - Drop > 5.0 pt  : REJECT (0 SCORE) -> Official score zeroed out (exit 3)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


def load_score(path_or_num: str) -> float:
    p = Path(path_or_num)
    if p.exists():
        data: Any = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("accuracy", "score", "overall_accuracy", "acc", "avg_score"):
                if key in data:
                    val = float(data[key])
                    return val * 100.0 if val <= 1.0 else val
        raise ValueError(f"Could not find accuracy/score field in {p}")
    val = float(path_or_num)
    return val * 100.0 if val <= 1.0 else val


def evaluate_gate(baseline_score: float, candidate_score: float) -> Dict[str, Any]:
    drop = round(baseline_score - candidate_score, 3)
    if drop <= 1.0:
        status = "PASS_SAFE"
        exit_code = 0
        msg = "安全放行：精度掉点 <= 1.0 分，满足方向二无损加速标准。"
    elif drop <= 2.0:
        status = "WARN_NEAR_CLIFF"
        exit_code = 0
        msg = "风险提示：掉点位于 (1.0, 2.0] 区间，逼近 2 分扣 50% 红线，建议复测确认方差！"
    elif drop <= 5.0:
        status = "FAIL_HALF_PENALTY"
        exit_code = 2
        msg = "触发红线：掉点 > 2.0 分，官方规则扣 50% 分数！建议回滚该优化。"
    else:
        status = "REJECT_ZERO_SCORE"
        exit_code = 3
        msg = "严重超标：掉点 > 5.0 分，官方规则直接扣完（计 0 分）！严禁合入。"

    return {
        "baseline_score_100": round(baseline_score, 3),
        "candidate_score_100": round(candidate_score, 3),
        "drop_points": drop,
        "status": status,
        "exit_code": exit_code,
        "message": msg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 sgl-eval 1000-question accuracy gatekeeper.")
    parser.add_argument("--baseline", required=True, help="Baseline score (0-100 or 0-1) or JSON file")
    parser.add_argument("--candidate", required=True, help="Candidate score (0-100 or 0-1) or JSON file")
    parser.add_argument("--tag", default="candidate", help="Optimization tag name")
    parser.add_argument("--out", default="", help="Optional path to save gate JSON")
    args = parser.parse_args()

    b_score = load_score(args.baseline)
    c_score = load_score(args.candidate)
    result = evaluate_gate(b_score, c_score)
    result["tag"] = args.tag

    print("================ Track 2 Accuracy Gate (sgl-eval) ================")
    print(f"  Tag             : {args.tag}")
    print(f"  Baseline Score  : {result['baseline_score_100']:.2f}")
    print(f"  Candidate Score : {result['candidate_score_100']:.2f}")
    print(f"  Accuracy Drop   : {result['drop_points']:+.2f} pts")
    print(f"  Verdict         : {result['status']}")
    print(f"  Note            : {result['message']}")
    print("==================================================================")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    sys.exit(result["exit_code"])


if __name__ == "__main__":
    main()

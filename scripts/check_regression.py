from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_eval_dashboard.service import compare_runs_service

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/eval_runs.db")
    parser.add_argument("--baseline-run-id", type=int, required=True)
    parser.add_argument("--candidate-run-id", type=int, required=True)
    parser.add_argument("--policy-path", default="config/regression_policy.yaml")
    parser.add_argument("--output-json", default="artifacts/regression_report.json")
    args = parser.parse_args()

    report = compare_runs_service(
        args.db_path,
        baseline_run_id=args.baseline_run_id,
        candidate_run_id=args.candidate_run_id,
        policy_path=args.policy_path,
    )
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "violations": report["violations"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

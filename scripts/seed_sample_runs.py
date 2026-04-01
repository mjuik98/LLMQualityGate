from __future__ import annotations

import argparse
from pathlib import Path

from llm_eval_dashboard.providers import build_provider
from llm_eval_dashboard.runner import run_experiment
from llm_eval_dashboard.service import compare_runs_service

PROFILES = [
    ("sample:baseline-v1", "baseline-v1"),
    ("sample:candidate-v2", "candidate-v2"),
    ("sample:candidate-v3-regressed", "candidate-v3-regressed"),
]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/eval_runs.db")
    parser.add_argument("--dataset-path", default="data/sample_eval_set.jsonl")
    parser.add_argument("--policy-path", default="config/regression_policy.yaml")
    args = parser.parse_args()

    created = []
    for provider_name, run_name in PROFILES:
        run_id = run_experiment(
            db_path=args.db_path,
            dataset_path=args.dataset_path,
            provider=build_provider(provider_name),
            run_name=run_name,
            config={"seeded": True},
        )
        created.append((run_name, run_id))

    compare_12 = compare_runs_service(
        args.db_path,
        baseline_run_id=created[0][1],
        candidate_run_id=created[1][1],
        policy_path=args.policy_path,
    )
    compare_23 = compare_runs_service(
        args.db_path,
        baseline_run_id=created[1][1],
        candidate_run_id=created[2][1],
        policy_path=args.policy_path,
    )

    report_dir = Path(args.db_path).parent
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report_baseline_to_candidate_v2.json").write_text(
        __import__("json").dumps(compare_12, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (report_dir / "report_candidate_v2_to_regressed_v3.json").write_text(
        __import__("json").dumps(compare_23, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Seeded runs:")
    for name, run_id in created:
        print(f"  {name}: run_id={run_id}")

if __name__ == "__main__":
    main()

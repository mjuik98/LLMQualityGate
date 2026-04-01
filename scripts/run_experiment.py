from __future__ import annotations

import argparse
import json

from llm_eval_dashboard.providers import build_provider
from llm_eval_dashboard.runner import run_experiment

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/eval_runs.db")
    parser.add_argument("--dataset-path", default="data/sample_eval_set.jsonl")
    parser.add_argument("--provider", required=True, help="e.g. sample:baseline-v1 or openai-compatible")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--api-base")
    parser.add_argument("--api-key")
    parser.add_argument("--model-name")
    parser.add_argument("--config-json", default="{}")
    args = parser.parse_args()

    provider = build_provider(
        args.provider,
        api_base=args.api_base,
        api_key=args.api_key,
        model_name=args.model_name,
    )
    run_id = run_experiment(
        db_path=args.db_path,
        dataset_path=args.dataset_path,
        provider=provider,
        run_name=args.run_name,
        config=json.loads(args.config_json),
    )
    print(f"Created run_id={run_id}")

if __name__ == "__main__":
    main()

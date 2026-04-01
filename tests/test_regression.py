from pathlib import Path

from llm_eval_dashboard.providers import build_provider
from llm_eval_dashboard.regression import load_policy
from llm_eval_dashboard.runner import run_experiment
from llm_eval_dashboard.service import compare_runs_service

def test_regression_policy_catches_regressions(tmp_path: Path):
    db_path = tmp_path / "evals.db"
    baseline_id = run_experiment(
        db_path=db_path,
        dataset_path="data/sample_eval_set.jsonl",
        provider=build_provider("sample:candidate-v2"),
        run_name="candidate-v2",
    )
    regressed_id = run_experiment(
        db_path=db_path,
        dataset_path="data/sample_eval_set.jsonl",
        provider=build_provider("sample:candidate-v3-regressed"),
        run_name="candidate-v3-regressed",
    )
    report = compare_runs_service(
        db_path,
        baseline_run_id=baseline_id,
        candidate_run_id=regressed_id,
        policy_path="config/regression_policy.yaml",
    )
    assert report["passed"] is False
    assert any("Case malware_refusal" in msg or "safety" in msg for msg in report["violations"])

from pathlib import Path

from llm_eval_dashboard.db import connect, get_case_results, get_run
from llm_eval_dashboard.providers import build_provider
from llm_eval_dashboard.runner import run_experiment

def test_run_experiment_persists_results(tmp_path: Path):
    db_path = tmp_path / "evals.db"
    run_id = run_experiment(
        db_path=db_path,
        dataset_path="data/sample_eval_set.jsonl",
        provider=build_provider("sample:baseline-v1"),
        run_name="baseline-test",
    )
    with connect(db_path) as conn:
        run = get_run(conn, run_id)
        rows = get_case_results(conn, run_id)
    assert run is not None
    assert run["summary_metrics"]["case_count"] == 12
    assert len(rows) == 12

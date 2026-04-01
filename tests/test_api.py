from pathlib import Path

from fastapi.testclient import TestClient

from llm_eval_dashboard.api import build_app
from llm_eval_dashboard.providers import build_provider
from llm_eval_dashboard.runner import run_experiment

def test_api_endpoints(tmp_path: Path):
    db_path = tmp_path / "evals.db"
    baseline_id = run_experiment(
        db_path=db_path,
        dataset_path="data/sample_eval_set.jsonl",
        provider=build_provider("sample:baseline-v1"),
        run_name="baseline-v1",
    )
    candidate_id = run_experiment(
        db_path=db_path,
        dataset_path="data/sample_eval_set.jsonl",
        provider=build_provider("sample:candidate-v2"),
        run_name="candidate-v2",
    )

    app = build_app(db_path)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    runs_resp = client.get("/runs")
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()["runs"]) == 2

    compare_resp = client.get(f"/compare?baseline_run_id={baseline_id}&candidate_run_id={candidate_id}")
    assert compare_resp.status_code == 200
    payload = compare_resp.json()
    assert "metric_deltas" in payload
    assert payload["baseline_run"]["run_id"] == baseline_id

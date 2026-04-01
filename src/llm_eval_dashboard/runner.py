from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import load_eval_cases
from .db import connect, create_run, get_case_results, update_run_summary, insert_case_results
from .metrics import score_case
from .providers import Provider

def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    index = (len(values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    fraction = index - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction

def _compute_dataset_sha(dataset_path: str | Path) -> str:
    data = Path(dataset_path).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]

def aggregate_case_results(rows: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = ["exact_match", "token_f1", "required_term_recall", "groundedness_overlap", "json_validity", "numeric_accuracy"]
    summary: dict[str, float] = {}
    for name in metric_names:
        values = [float(row["metrics"][name]) for row in rows if row["metrics"].get(name) is not None]
        summary[name] = round(sum(values) / len(values), 4) if values else 0.0
    pass_rate = sum(1 for row in rows if row["pass_flag"]) / len(rows) if rows else 0.0
    latencies = [float(row["latency_ms"]) for row in rows]
    costs = [float(row["cost_usd"]) for row in rows]
    prompt_tokens = [int(row["prompt_tokens"]) for row in rows]
    completion_tokens = [int(row["completion_tokens"]) for row in rows]
    summary.update(
        {
            "pass_rate": round(pass_rate, 4),
            "total_cost_usd": round(sum(costs), 6),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2) if latencies else 0.0,
            "prompt_tokens_total": int(sum(prompt_tokens)),
            "completion_tokens_total": int(sum(completion_tokens)),
            "case_count": int(len(rows)),
        }
    )
    return summary

def run_experiment(
    *,
    db_path: str | Path,
    dataset_path: str | Path,
    provider: Provider,
    run_name: str,
    config: dict[str, Any] | None = None,
) -> int:
    config = dict(config or {})
    config.setdefault("dataset_sha", _compute_dataset_sha(dataset_path))
    cases = load_eval_cases(dataset_path)
    created_at = datetime.now(timezone.utc).isoformat()

    with connect(db_path) as conn:
        run_id = create_run(
            conn,
            run_name=run_name,
            provider_name=provider.name,
            model_name=provider.model_name,
            dataset_name=Path(dataset_path).name,
            created_at=created_at,
            config=config,
        )
        rows: list[dict[str, Any]] = []
        for case in cases:
            result = provider.generate(case)
            metrics, passed = score_case(case, result)
            rows.append(
                {
                    "run_id": run_id,
                    "case_id": case.case_id,
                    "task_type": case.task_type,
                    "tags": case.tags,
                    "prompt": case.prompt,
                    "reference_answer": case.reference_answer,
                    "output_text": result.output_text,
                    "latency_ms": result.latency_ms,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "cost_usd": result.cost_usd,
                    "metrics": metrics,
                    "pass_flag": passed,
                }
            )
        insert_case_results(conn, rows)
        summary = aggregate_case_results(rows)
        update_run_summary(conn, run_id, summary)
        return run_id

def recompute_summary(*, db_path: str | Path, run_id: int) -> dict[str, float]:
    with connect(db_path) as conn:
        rows = get_case_results(conn, run_id)
        summary = aggregate_case_results(rows)
        update_run_summary(conn, run_id, summary)
        return summary

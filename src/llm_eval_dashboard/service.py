from __future__ import annotations

from pathlib import Path
from typing import Any

from .db import connect, get_case_results, get_run, list_runs
from .regression import compare_runs, load_policy

def list_runs_service(db_path: str | Path) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return list_runs(conn)

def get_run_service(db_path: str | Path, run_id: int) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        return get_run(conn, run_id)

def get_run_cases_service(
    db_path: str | Path,
    run_id: int,
    *,
    only_failures: bool = False,
    tag: str | None = None,
) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = get_case_results(conn, run_id)
    if only_failures:
        rows = [row for row in rows if not row["pass_flag"]]
    if tag:
        rows = [row for row in rows if tag in row["tags"]]
    return rows

def compare_runs_service(
    db_path: str | Path,
    *,
    baseline_run_id: int,
    candidate_run_id: int,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    policy = load_policy(policy_path)
    return compare_runs(
        db_path=db_path,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        policy=policy,
    )

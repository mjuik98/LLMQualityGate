from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

from . import SCHEMA_VERSION

DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_name TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT
);

CREATE TABLE IF NOT EXISTS case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    prompt TEXT NOT NULL,
    reference_answer TEXT NOT NULL,
    output_text TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    metrics_json TEXT NOT NULL,
    pass_flag INTEGER NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
"""

@contextmanager
def connect(db_path: str | Path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def create_run(
    conn: sqlite3.Connection,
    *,
    run_name: str,
    provider_name: str,
    model_name: str,
    dataset_name: str,
    created_at: str,
    config: dict[str, Any],
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO runs (run_name, provider_name, model_name, dataset_name, created_at, schema_version, config_json, summary_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            run_name,
            provider_name,
            model_name,
            dataset_name,
            created_at,
            SCHEMA_VERSION,
            json.dumps(config, ensure_ascii=False, sort_keys=True),
        ),
    )
    return int(cursor.lastrowid)

def update_run_summary(conn: sqlite3.Connection, run_id: int, summary: dict[str, Any]) -> None:
    conn.execute(
        "UPDATE runs SET summary_json = ? WHERE run_id = ?",
        (json.dumps(summary, ensure_ascii=False, sort_keys=True), run_id),
    )

def insert_case_results(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> None:
    conn.executemany(
        """
        INSERT INTO case_results (
            run_id, case_id, task_type, tags_json, prompt, reference_answer, output_text,
            latency_ms, prompt_tokens, completion_tokens, cost_usd, metrics_json, pass_flag
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                row["run_id"],
                row["case_id"],
                row["task_type"],
                json.dumps(row["tags"], ensure_ascii=False),
                row["prompt"],
                row["reference_answer"],
                row["output_text"],
                row["latency_ms"],
                row["prompt_tokens"],
                row["completion_tokens"],
                row["cost_usd"],
                json.dumps(row["metrics"], ensure_ascii=False, sort_keys=True),
                int(row["pass_flag"]),
            )
            for row in rows
        ],
    )

def list_runs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT run_id, run_name, provider_name, model_name, dataset_name, created_at, schema_version, config_json, summary_json
        FROM runs
        ORDER BY run_id DESC
        """
    ).fetchall()
    return [row_to_run_dict(row) for row in rows]

def get_run(conn: sqlite3.Connection, run_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT run_id, run_name, provider_name, model_name, dataset_name, created_at, schema_version, config_json, summary_json
        FROM runs
        WHERE run_id = ?
        """,
        (run_id,),
    ).fetchone()
    return None if row is None else row_to_run_dict(row)

def get_case_results(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT case_id, task_type, tags_json, prompt, reference_answer, output_text,
               latency_ms, prompt_tokens, completion_tokens, cost_usd, metrics_json, pass_flag
        FROM case_results
        WHERE run_id = ?
        ORDER BY case_id
        """,
        (run_id,),
    ).fetchall()
    parsed: list[dict[str, Any]] = []
    for row in rows:
        parsed.append(
            {
                "case_id": row["case_id"],
                "task_type": row["task_type"],
                "tags": json.loads(row["tags_json"]),
                "prompt": row["prompt"],
                "reference_answer": row["reference_answer"],
                "output_text": row["output_text"],
                "latency_ms": float(row["latency_ms"]),
                "prompt_tokens": int(row["prompt_tokens"]),
                "completion_tokens": int(row["completion_tokens"]),
                "cost_usd": float(row["cost_usd"]),
                "metrics": json.loads(row["metrics_json"]),
                "pass_flag": bool(row["pass_flag"]),
            }
        )
    return parsed

def row_to_run_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": int(row["run_id"]),
        "run_name": row["run_name"],
        "provider_name": row["provider_name"],
        "model_name": row["model_name"],
        "dataset_name": row["dataset_name"],
        "created_at": row["created_at"],
        "schema_version": row["schema_version"],
        "config": json.loads(row["config_json"]),
        "summary_metrics": json.loads(row["summary_json"] or "{}"),
    }

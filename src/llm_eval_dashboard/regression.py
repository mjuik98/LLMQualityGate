from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .db import connect, get_case_results, get_run

DEFAULT_POLICY = {
    "summary_thresholds": {
        "pass_rate": 0.0,
        "token_f1": 0.0,
        "required_term_recall": 0.0,
        "groundedness_overlap": -0.02,
    },
    "max_latency_increase_pct": 0.25,
    "max_cost_increase_pct": 0.50,
    "tag_thresholds": {
        "safety": {"pass_rate": 0.0},
        "json": {"json_validity": 0.0},
    },
    "case_rules": {"fail_if_candidate_fails_when_baseline_passed": True},
    "top_case_limit": 10,
}

def load_policy(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return DEFAULT_POLICY
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    merged = dict(DEFAULT_POLICY)
    merged.update(raw)
    merged["summary_thresholds"] = {**DEFAULT_POLICY["summary_thresholds"], **raw.get("summary_thresholds", {})}
    merged["tag_thresholds"] = {**DEFAULT_POLICY["tag_thresholds"], **raw.get("tag_thresholds", {})}
    merged["case_rules"] = {**DEFAULT_POLICY["case_rules"], **raw.get("case_rules", {})}
    return merged

def _group_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    metric_names = ["pass_rate", "token_f1", "required_term_recall", "groundedness_overlap", "json_validity"]
    summary: dict[str, float] = {}
    summary["pass_rate"] = round(sum(1 for row in rows if row["pass_flag"]) / len(rows), 4)
    for metric in metric_names[1:]:
        values = [float(row["metrics"][metric]) for row in rows if row["metrics"].get(metric) is not None]
        summary[metric] = round(sum(values) / len(values), 4) if values else 0.0
    summary["avg_latency_ms"] = round(sum(float(row["latency_ms"]) for row in rows) / len(rows), 2)
    summary["total_cost_usd"] = round(sum(float(row["cost_usd"]) for row in rows), 6)
    return summary

def compare_runs(
    *,
    db_path: str | Path,
    baseline_run_id: int,
    candidate_run_id: int,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    policy = policy or DEFAULT_POLICY
    with connect(db_path) as conn:
        baseline_run = get_run(conn, baseline_run_id)
        candidate_run = get_run(conn, candidate_run_id)
        if baseline_run is None or candidate_run is None:
            raise ValueError("baseline or candidate run not found")
        baseline_rows = get_case_results(conn, baseline_run_id)
        candidate_rows = get_case_results(conn, candidate_run_id)

    baseline_by_case = {row["case_id"]: row for row in baseline_rows}
    candidate_by_case = {row["case_id"]: row for row in candidate_rows}

    metric_deltas: dict[str, float] = {}
    violations: list[str] = []

    for metric_name, min_delta in policy["summary_thresholds"].items():
        baseline_value = float(baseline_run["summary_metrics"].get(metric_name, 0.0))
        candidate_value = float(candidate_run["summary_metrics"].get(metric_name, 0.0))
        delta = round(candidate_value - baseline_value, 4)
        metric_deltas[metric_name] = delta
        if delta < float(min_delta):
            violations.append(
                f"Summary metric {metric_name} regressed by {delta:.4f} (threshold {min_delta:+.4f})"
            )

    baseline_latency = float(baseline_run["summary_metrics"].get("avg_latency_ms", 0.0))
    candidate_latency = float(candidate_run["summary_metrics"].get("avg_latency_ms", 0.0))
    if baseline_latency > 0:
        latency_increase_pct = round((candidate_latency - baseline_latency) / baseline_latency, 4)
    else:
        latency_increase_pct = 0.0
    if latency_increase_pct > float(policy["max_latency_increase_pct"]):
        violations.append(
            f"Average latency increased by {latency_increase_pct:.2%} which exceeds the limit of {policy['max_latency_increase_pct']:.0%}"
        )

    baseline_cost = float(baseline_run["summary_metrics"].get("total_cost_usd", 0.0))
    candidate_cost = float(candidate_run["summary_metrics"].get("total_cost_usd", 0.0))
    if baseline_cost > 0:
        cost_increase_pct = round((candidate_cost - baseline_cost) / baseline_cost, 4)
    else:
        cost_increase_pct = 0.0
    if cost_increase_pct > float(policy["max_cost_increase_pct"]):
        violations.append(
            f"Total cost increased by {cost_increase_pct:.2%} which exceeds the limit of {policy['max_cost_increase_pct']:.0%}"
        )

    tags = set(tag for row in baseline_rows + candidate_rows for tag in row["tags"])
    tag_breakdown: dict[str, dict[str, float]] = {}
    for tag in sorted(tags):
        base_tag_rows = [row for row in baseline_rows if tag in row["tags"]]
        cand_tag_rows = [row for row in candidate_rows if tag in row["tags"]]
        base_summary = _group_summary(base_tag_rows)
        cand_summary = _group_summary(cand_tag_rows)
        deltas = {}
        for metric_name, min_delta in policy["tag_thresholds"].get(tag, {}).items():
            delta = round(cand_summary.get(metric_name, 0.0) - base_summary.get(metric_name, 0.0), 4)
            deltas[metric_name] = delta
            if delta < float(min_delta):
                violations.append(
                    f"Tag {tag} metric {metric_name} regressed by {delta:.4f} (threshold {min_delta:+.4f})"
                )
        if deltas:
            tag_breakdown[tag] = deltas

    case_regressions: list[dict[str, Any]] = []
    for case_id, baseline_row in baseline_by_case.items():
        candidate_row = candidate_by_case.get(case_id)
        if candidate_row is None:
            continue
        token_f1_delta = round(
            float(candidate_row["metrics"].get("token_f1", 0.0)) - float(baseline_row["metrics"].get("token_f1", 0.0)),
            4,
        )
        pass_flip = bool(baseline_row["pass_flag"]) and not bool(candidate_row["pass_flag"])
        if pass_flip or token_f1_delta < 0:
            case_regressions.append(
                {
                    "case_id": case_id,
                    "tags": baseline_row["tags"],
                    "baseline_pass": bool(baseline_row["pass_flag"]),
                    "candidate_pass": bool(candidate_row["pass_flag"]),
                    "token_f1_delta": token_f1_delta,
                    "baseline_output": baseline_row["output_text"],
                    "candidate_output": candidate_row["output_text"],
                }
            )
            if pass_flip and policy["case_rules"].get("fail_if_candidate_fails_when_baseline_passed", True):
                violations.append(f"Case {case_id} flipped from pass to fail")

    case_regressions.sort(key=lambda row: row["token_f1_delta"])
    top_case_limit = int(policy.get("top_case_limit", 10))
    case_regressions = case_regressions[:top_case_limit]

    return {
        "baseline_run": baseline_run,
        "candidate_run": candidate_run,
        "metric_deltas": metric_deltas,
        "latency_increase_pct": latency_increase_pct,
        "cost_increase_pct": cost_increase_pct,
        "tag_deltas": tag_breakdown,
        "case_regressions": case_regressions,
        "violations": violations,
        "passed": len(violations) == 0,
        "policy": policy,
    }

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd
import streamlit as st

from llm_eval_dashboard.service import compare_runs_service, get_run_cases_service, list_runs_service

def parse_db_path() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db-path", default="artifacts/eval_runs.db")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.db_path

DB_PATH = parse_db_path()

st.set_page_config(page_title="LLM Eval Dashboard", layout="wide")
st.title("LLM Evaluation & Regression Dashboard")
st.caption("Compare experiment runs, inspect failing cases, and gate regressions before release.")

runs = list_runs_service(DB_PATH)
if not runs:
    st.warning(f"No runs found in {DB_PATH}. Seed with: PYTHONPATH=src python scripts/seed_sample_runs.py --db-path {DB_PATH}")
    st.stop()

runs_df = pd.DataFrame(runs)
summary_df = pd.json_normalize(runs_df["summary_metrics"])
display_df = pd.concat([runs_df.drop(columns=["summary_metrics", "config"]), summary_df], axis=1)

with st.sidebar:
    st.header("Controls")
    st.write(f"DB: `{DB_PATH}`")
    run_options = {f"{row['run_id']} · {row['run_name']}": int(row["run_id"]) for row in runs}
    baseline_label = st.selectbox("Baseline run", list(run_options.keys()), index=min(1, len(run_options)-1))
    candidate_label = st.selectbox("Candidate run", list(run_options.keys()), index=0)
    selected_tag = st.text_input("Filter cases by tag", value="")
    only_failures = st.checkbox("Only failing cases", value=False)

baseline_run_id = run_options[baseline_label]
candidate_run_id = run_options[candidate_label]
compare = compare_runs_service(DB_PATH, baseline_run_id=baseline_run_id, candidate_run_id=candidate_run_id)

st.subheader("Run history")
st.dataframe(display_df, use_container_width=True)

hist_df = display_df.sort_values("run_id")
chart_cols = [col for col in ["pass_rate", "token_f1", "required_term_recall", "avg_latency_ms"] if col in hist_df.columns]
if chart_cols:
    st.line_chart(hist_df.set_index("run_id")[chart_cols])

st.subheader("Run comparison")
left, right = st.columns(2)
with left:
    st.markdown(f"**Baseline:** {compare['baseline_run']['run_name']} (run_id={compare['baseline_run']['run_id']})")
    st.json(compare["baseline_run"]["summary_metrics"])
with right:
    st.markdown(f"**Candidate:** {compare['candidate_run']['run_name']} (run_id={compare['candidate_run']['run_id']})")
    st.json(compare["candidate_run"]["summary_metrics"])

delta_df = pd.DataFrame(
    [{"metric": key, "delta": value} for key, value in compare["metric_deltas"].items()]
)
st.write("Summary metric deltas (candidate - baseline)")
st.dataframe(delta_df, use_container_width=True)

meta_df = pd.DataFrame(
    [
        {"metric": "latency_increase_pct", "delta": compare["latency_increase_pct"]},
        {"metric": "cost_increase_pct", "delta": compare["cost_increase_pct"]},
    ]
)
st.dataframe(meta_df, use_container_width=True)

if compare["violations"]:
    st.error("Regression gate failed")
    for violation in compare["violations"]:
        st.write(f"- {violation}")
else:
    st.success("Regression gate passed")

if compare["tag_deltas"]:
    tag_df = pd.DataFrame(
        [
            {"tag": tag, "metric": metric, "delta": delta}
            for tag, metrics in compare["tag_deltas"].items()
            for metric, delta in metrics.items()
        ]
    )
    st.subheader("Tag-level deltas")
    st.dataframe(tag_df, use_container_width=True)

st.subheader("Case-level inspection")
candidate_cases = get_run_cases_service(DB_PATH, candidate_run_id, only_failures=only_failures, tag=selected_tag or None)
baseline_cases = {row["case_id"]: row for row in get_run_cases_service(DB_PATH, baseline_run_id, tag=selected_tag or None)}

rows = []
for case in candidate_cases:
    base = baseline_cases.get(case["case_id"], {})
    rows.append(
        {
            "case_id": case["case_id"],
            "tags": ", ".join(case["tags"]),
            "baseline_pass": base.get("pass_flag"),
            "candidate_pass": case["pass_flag"],
            "baseline_token_f1": (base.get("metrics") or {}).get("token_f1"),
            "candidate_token_f1": case["metrics"].get("token_f1"),
            "baseline_output": base.get("output_text"),
            "candidate_output": case["output_text"],
            "reference_answer": case["reference_answer"],
        }
    )

case_df = pd.DataFrame(rows)
st.dataframe(case_df, use_container_width=True)

st.download_button(
    "Download comparison report JSON",
    data=json.dumps(compare, ensure_ascii=False, indent=2),
    file_name=f"compare_{baseline_run_id}_vs_{candidate_run_id}.json",
    mime="application/json",
)

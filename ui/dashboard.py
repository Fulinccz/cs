from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"

st.set_page_config(page_title="STT Evaluator Dashboard", layout="wide")
st.title("Best-in-Class Voice Evaluation Engine")
st.caption("Leaderboard for STT providers across accuracy, latency, cost, reliability, and proxy quality.")

files = sorted(RESULTS_DIR.glob("stt_eval_run_*.json"), reverse=True)
if not files:
    st.info("No evaluation results found. Run eval/runner.py first.")
    st.stop()

selected = st.selectbox("Select a run", files, format_func=lambda p: p.name)
payload = json.loads(selected.read_text(encoding="utf-8"))
summary = payload["summary"]
samples = payload["samples"]
leaderboard = summary["leaderboard"]

leaderboard_df = pd.DataFrame([
    {
        "provider": row["provider"],
        "rank_score": row["rank_score"],
        "success_rate": row["aggregate_metrics"]["success_rate"],
        "ground_truth_coverage": row["aggregate_metrics"].get("ground_truth_coverage", 0.0),
        "avg_accuracy": row["aggregate_metrics"]["avg_accuracy"],
        "avg_proxy_text_score": row["aggregate_metrics"].get("avg_proxy_text_score", 0.0),
        "avg_wer": row["aggregate_metrics"]["avg_wer"],
        "avg_ttft_ms": row["aggregate_metrics"]["avg_ttft_ms"],
        "p95_ttft_ms": row["aggregate_metrics"]["p95_ttft_ms"],
        "p99_ttft_ms": row["aggregate_metrics"].get("p99_ttft_ms", 0.0),
        "avg_total_ms": row["aggregate_metrics"]["avg_total_processing_time_ms"],
        "p95_total_ms": row["aggregate_metrics"]["p95_total_processing_time_ms"],
        "p99_total_ms": row["aggregate_metrics"].get("p99_total_processing_time_ms", 0.0),
        "avg_cost_usd": row["aggregate_metrics"]["avg_cost_usd"],
        "avg_rtf": row["aggregate_metrics"]["avg_realtime_factor"],
        "no_ground_truth_samples": row["aggregate_metrics"].get("no_ground_truth_samples", 0.0),
        "succeeded_samples": row["succeeded_samples"],
        "failed_samples": row["failed_samples"],
    }
    for row in leaderboard
])

sample_df = pd.DataFrame([
    {
        "sample_id": item["sample_id"],
        "provider": item["provider"],
        "status": item["status"],
        "error_type": item.get("error_type"),
        "wer": item["metrics"]["wer"],
        "cer": item["metrics"]["cer"],
        "accuracy": item["metrics"]["accuracy"],
        "proxy_text_score": item["metrics"].get("proxy_text_score", 0.0),
        "ttft_ms": item["metrics"]["time_to_first_token_ms"],
        "total_ms": item["metrics"]["total_processing_time_ms"],
        "cost_usd": item["metrics"]["estimated_cost_usd"],
        "rtf": item["metrics"]["realtime_factor"],
        "error_message": item.get("error_message"),
        "ground_truth": item["ground_truth"],
        "predicted_transcript": item["predicted_transcript"],
    }
    for item in samples
])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Run ID", summary["run_id"])
c2.metric("Ranking Mode", summary["ranking_mode"])
c3.metric("Dataset Samples", summary["total_samples"])
c4.metric("Provider Runs", summary["total_provider_runs"])

st.subheader("Leaderboard")
st.dataframe(leaderboard_df, use_container_width=True)

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.markdown("**Accuracy / Proxy Quality vs Latency**")
    y_axis = "avg_accuracy" if leaderboard_df["ground_truth_coverage"].max() > 0 else "avg_proxy_text_score"
    st.scatter_chart(
        leaderboard_df,
        x="avg_total_ms",
        y=y_axis,
        color="provider",
        size="rank_score",
    )
with chart_col2:
    st.markdown("**Cost vs Rank Score**")
    st.bar_chart(leaderboard_df.set_index("provider")[["rank_score", "avg_cost_usd"]])

st.subheader("Per-sample Results")
provider_options = ["all"] + sorted(sample_df["provider"].unique().tolist())
status_options = ["all"] + sorted(sample_df["status"].unique().tolist())
error_options = ["all"] + sorted([str(x) for x in sample_df["error_type"].dropna().unique().tolist()])

filter_col1, filter_col2, filter_col3 = st.columns(3)
with filter_col1:
    selected_provider = st.selectbox("Filter by provider", provider_options)
with filter_col2:
    selected_status = st.selectbox("Filter by status", status_options)
with filter_col3:
    selected_error = st.selectbox("Filter by error type", error_options)

filtered_df = sample_df.copy()
if selected_provider != "all":
    filtered_df = filtered_df[filtered_df["provider"] == selected_provider]
if selected_status != "all":
    filtered_df = filtered_df[filtered_df["status"] == selected_status]
if selected_error != "all":
    filtered_df = filtered_df[filtered_df["error_type"] == selected_error]

st.dataframe(filtered_df, use_container_width=True)

with st.expander("Run summary JSON"):
    st.json(summary)

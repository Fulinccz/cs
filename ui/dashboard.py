from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"


def fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_percent(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.1f}%"


def fmt_ms(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.0f} ms"


def fmt_cost(value: Any) -> str:
    if value is None:
        return "-"
    return f"${float(value):.6f}"


def render_key_value_table(rows: list[tuple[str, str]]) -> None:
    body = "".join(
        f"<tr><td style='padding:6px 10px;font-weight:600'>{escape(key)}</td>"
        f"<td style='padding:6px 10px'>{escape(value)}</td></tr>"
        for key, value in rows
    )
    st.markdown(
        (
            "<table style='width:100%;border-collapse:collapse;border:1px solid #e5e7eb'>"
            f"{body}</table>"
        ),
        unsafe_allow_html=True,
    )


def render_provider_card(row: dict[str, Any], quality_label: str, quality_key: str) -> None:
    st.markdown(f"### {row['provider']}")
    top_col1, top_col2, top_col3 = st.columns(3)
    top_col1.metric("Rank Score", fmt_number(row["rank_score"]))
    top_col2.metric("Success Rate", fmt_percent(row["success_rate"]))
    top_col3.metric(quality_label, fmt_percent(row[quality_key]))
    st.progress(max(0.0, min(float(row["success_rate"]), 1.0)))

    render_key_value_table(
        [
            ("Ground Truth Coverage", fmt_percent(row["ground_truth_coverage"])),
            ("Avg WER", fmt_number(row["avg_wer"], 3)),
            ("Avg TTFT", fmt_ms(row["avg_ttft_ms"])),
            ("P95 TTFT", fmt_ms(row["p95_ttft_ms"])),
            ("Avg Total Time", fmt_ms(row["avg_total_ms"])),
            ("P95 Total Time", fmt_ms(row["p95_total_ms"])),
            ("Avg Cost", fmt_cost(row["avg_cost_usd"])),
            ("Avg RTF", fmt_number(row["avg_rtf"], 3)),
            ("Succeeded Samples", str(row["succeeded_samples"])),
            ("Failed Samples", str(row["failed_samples"])),
        ]
    )


def render_sample_card(row: dict[str, Any], quality_label: str, quality_key: str) -> None:
    status_icon = "OK" if row["status"] == "success" else "ERR"
    title = f"{status_icon} {row['sample_id']} | {row['provider']} | {row['status']}"
    with st.expander(title):
        meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
        meta_col1.metric("WER", fmt_number(row["wer"], 3))
        meta_col2.metric(quality_label, fmt_percent(row[quality_key]))
        meta_col3.metric("TTFT", fmt_ms(row["ttft_ms"]))
        meta_col4.metric("Total Time", fmt_ms(row["total_ms"]))

        render_key_value_table(
            [
                ("Error Type", row["error_type"] or "-"),
                ("Estimated Cost", fmt_cost(row["cost_usd"])),
                ("Realtime Factor", fmt_number(row["rtf"], 3)),
                ("Error Message", row["error_message"] or "-"),
            ]
        )

        transcript_col1, transcript_col2 = st.columns(2)
        with transcript_col1:
            st.markdown("**Ground Truth**")
            st.code(row["ground_truth"] or "-", language="text")
        with transcript_col2:
            st.markdown("**Predicted Transcript**")
            st.code(row["predicted_transcript"] or "-", language="text")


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

leaderboard_rows: list[dict[str, Any]] = [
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
        "avg_total_ms": row["aggregate_metrics"]["avg_total_processing_time_ms"],
        "p95_total_ms": row["aggregate_metrics"]["p95_total_processing_time_ms"],
        "avg_cost_usd": row["aggregate_metrics"]["avg_cost_usd"],
        "avg_rtf": row["aggregate_metrics"]["avg_realtime_factor"],
        "succeeded_samples": row["succeeded_samples"],
        "failed_samples": row["failed_samples"],
    }
    for row in leaderboard
]

sample_rows: list[dict[str, Any]] = [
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
]

has_ground_truth = any(row["ground_truth_coverage"] > 0 for row in leaderboard_rows)
quality_label = "Avg Accuracy" if has_ground_truth else "Proxy Quality"
quality_key = "avg_accuracy" if has_ground_truth else "avg_proxy_text_score"
sample_quality_label = "Accuracy" if has_ground_truth else "Proxy Quality"
sample_quality_key = "accuracy" if has_ground_truth else "proxy_text_score"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Run ID", summary["run_id"])
c2.metric("Ranking Mode", summary["ranking_mode"])
c3.metric("Dataset Samples", str(summary["total_samples"]))
c4.metric("Provider Runs", str(summary["total_provider_runs"]))

st.subheader("Leaderboard")
st.caption("Switched to basic components so the page stays usable even when local pandas/numpy binaries are broken.")
for row in sorted(leaderboard_rows, key=lambda item: item["rank_score"], reverse=True):
    render_provider_card(row, quality_label, quality_key)
    st.divider()

st.subheader("Per-sample Results")
provider_options = ["all"] + sorted({row["provider"] for row in sample_rows})
status_options = ["all"] + sorted({row["status"] for row in sample_rows})
error_options = ["all"] + sorted({row["error_type"] for row in sample_rows if row.get("error_type")})

filter_col1, filter_col2, filter_col3 = st.columns(3)
with filter_col1:
    selected_provider = st.selectbox("Filter by provider", provider_options)
with filter_col2:
    selected_status = st.selectbox("Filter by status", status_options)
with filter_col3:
    selected_error = st.selectbox("Filter by error type", error_options)

filtered_rows = sample_rows
if selected_provider != "all":
    filtered_rows = [row for row in filtered_rows if row["provider"] == selected_provider]
if selected_status != "all":
    filtered_rows = [row for row in filtered_rows if row["status"] == selected_status]
if selected_error != "all":
    filtered_rows = [row for row in filtered_rows if row.get("error_type") == selected_error]

count_col1, count_col2 = st.columns(2)
count_col1.metric("Visible Samples", str(len(filtered_rows)))
count_col2.metric("Failed Samples", str(sum(1 for row in filtered_rows if row["status"] != "success")))

if not filtered_rows:
    st.info("No samples match the current filters.")
else:
    for row in filtered_rows:
        render_sample_card(row, sample_quality_label, sample_quality_key)

with st.expander("Run summary JSON"):
    st.json(summary)
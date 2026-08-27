#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
streamlit run ui/dashboard.py

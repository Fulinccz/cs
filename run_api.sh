#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec python3.11 -m uvicorn agent_evaluator.app.main:app --host 0.0.0.0 --port 8000 --reload

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_evaluator.app.models.schemas import AudioSample


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "eval" / "golden.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_dataset(dataset_path: str | None = None) -> tuple[list[AudioSample], Path]:
    path = resolve_project_path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = [AudioSample(**item) for item in data]
    return samples, path


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

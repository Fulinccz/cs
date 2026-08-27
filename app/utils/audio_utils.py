from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".webm",
    ".flac",
    ".opus",
    ".speex",
    ".ogg",
}


class AudioValidationError(ValueError):
    pass


def resolve_audio_path(audio_path: str) -> Path:
    path = Path(audio_path)
    if path.is_absolute():
        return path
    return (Path(__file__).resolve().parents[2] / audio_path).resolve()


def is_supported_audio_format(audio_path: str) -> bool:
    return resolve_audio_path(audio_path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def validate_audio_file(audio_path: str) -> dict[str, Any]:
    path = resolve_audio_path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if not path.is_file():
        raise AudioValidationError(f"Audio path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioValidationError(f"Unsupported audio format: {path.suffix}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise AudioValidationError(f"Audio file is empty: {path}")
    return {
        "resolved_path": path,
        "format": path.suffix.lower().lstrip('.'),
        "size_bytes": size_bytes,
    }


def get_audio_duration_seconds(audio_path: str) -> float | None:
    path = resolve_audio_path(audio_path)
    if not path.exists():
        return None

    duration = _get_duration_with_wave(path)
    if duration is not None:
        return duration
    return _get_duration_with_ffprobe(path)


def _get_duration_with_wave(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    with contextlib.suppress(wave.Error, EOFError):
        with wave.open(str(path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if rate == 0:
                return None
            return frames / float(rate)
    return None


def _get_duration_with_ffprobe(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout or "{}")
        duration = payload.get("format", {}).get("duration")
        return float(duration) if duration is not None else None
    except (subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return None

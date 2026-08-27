from __future__ import annotations

import wave
from pathlib import Path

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


def resolve_audio_path(audio_path: str) -> Path:
    path = Path(audio_path)
    if path.is_absolute():
        return path
    return (Path(__file__).resolve().parents[2] / audio_path).resolve()


def is_supported_audio_format(audio_path: str) -> bool:
    return resolve_audio_path(audio_path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def get_audio_duration_seconds(audio_path: str) -> float | None:
    path = resolve_audio_path(audio_path)
    if not path.exists():
        return None
    if path.suffix.lower() != ".wav":
        return None
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        if rate == 0:
            return None
        return frames / float(rate)

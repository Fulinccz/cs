from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from app.models.schemas import STTRequest, STTResponse
from app.utils.audio_utils import (
    get_audio_duration_seconds,
    is_supported_audio_format,
    resolve_audio_path,
)


class STTService:
    """Unified wrapper for multiple STT providers."""

    def __init__(self) -> None:
        self.timeout_seconds = float(os.getenv("STT_HTTP_TIMEOUT_SECONDS", "60"))

    def transcribe(self, request: STTRequest) -> STTResponse:
        audio_path = resolve_audio_path(request.audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if not is_supported_audio_format(str(audio_path)):
            raise ValueError(f"Unsupported audio format: {audio_path.suffix}")

        audio_duration = get_audio_duration_seconds(str(audio_path))
        provider = request.provider
        normalized_request = request.model_copy(update={"audio_path": str(audio_path)})

        if provider == "mock_fast":
            return self._mock_fast(normalized_request, audio_duration)
        if provider == "mock_accurate":
            return self._mock_accurate(normalized_request, audio_duration)
        if provider == "openai_whisper":
            return self._transcribe_openai(normalized_request, audio_duration)
        if provider == "deepgram":
            return self._transcribe_deepgram(normalized_request, audio_duration)
        raise ValueError(f"Unsupported provider: {provider}")

    def _mock_fast(self, request: STTRequest, audio_duration: float | None) -> STTResponse:
        truth = str(request.metadata.get("ground_truth", ""))
        degraded = self._drop_every_nth_word(truth, n=4) or truth[:40]
        return STTResponse(
            provider=request.provider,
            transcript=degraded,
            time_to_first_token_ms=140.0,
            total_processing_time_ms=420.0,
            audio_duration_seconds=audio_duration,
            estimated_cost_usd=self._estimate_cost(audio_duration, 0.003),
            ttft_source="estimated",
            raw_response={"mode": "mock_fast", "audio_path": request.audio_path},
        )

    def _mock_accurate(self, request: STTRequest, audio_duration: float | None) -> STTResponse:
        truth = str(request.metadata.get("ground_truth", ""))
        cleaned = " ".join(truth.split())
        return STTResponse(
            provider=request.provider,
            transcript=cleaned,
            time_to_first_token_ms=280.0,
            total_processing_time_ms=950.0,
            audio_duration_seconds=audio_duration,
            estimated_cost_usd=self._estimate_cost(audio_duration, 0.006),
            ttft_source="estimated",
            raw_response={"mode": "mock_accurate", "audio_path": request.audio_path},
        )

    def _transcribe_openai(self, request: STTRequest, audio_duration: float | None) -> STTResponse:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")

        audio_path = Path(request.audio_path)
        headers = {"Authorization": f"Bearer {api_key}"}
        data: dict[str, Any] = {
            "model": os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
        }
        if request.language:
            data["language"] = request.language

        start = time.perf_counter()
        with audio_path.open("rb") as audio_file:
            files = {
                "file": (audio_path.name, audio_file, self._guess_content_type(audio_path.suffix)),
            }
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files=files,
                )
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        payload = response.json()
        transcript = str(payload.get("text", "")).strip()
        ttft_ms = self._estimate_ttft_from_total(elapsed_ms)
        return STTResponse(
            provider=request.provider,
            transcript=transcript,
            time_to_first_token_ms=ttft_ms,
            total_processing_time_ms=round(elapsed_ms, 3),
            audio_duration_seconds=audio_duration,
            estimated_cost_usd=self._estimate_cost(audio_duration, 0.006),
            ttft_source="estimated",
            raw_response={
                "provider": "openai",
                "model": data["model"],
                "http_status": response.status_code,
                "response": payload,
            },
        )

    def _transcribe_deepgram(self, request: STTRequest, audio_duration: float | None) -> STTResponse:
        api_key = os.getenv("DEEPGRAM_API_KEY")
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is not set")

        audio_path = Path(request.audio_path)
        params: dict[str, Any] = {
            "model": os.getenv("DEEPGRAM_STT_MODEL", "nova-2"),
            "smart_format": "true",
        }
        if request.language:
            params["language"] = request.language

        headers = {
            "Authorization": f"Token {api_key}",
            "Content-Type": self._guess_content_type(audio_path.suffix),
        }

        start = time.perf_counter()
        with audio_path.open("rb") as audio_file:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(
                    "https://api.deepgram.com/v1/listen",
                    headers=headers,
                    params=params,
                    content=audio_file.read(),
                )
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        payload = response.json()
        transcript = self._extract_deepgram_transcript(payload)
        ttft_ms = self._estimate_ttft_from_total(elapsed_ms)
        return STTResponse(
            provider=request.provider,
            transcript=transcript,
            time_to_first_token_ms=ttft_ms,
            total_processing_time_ms=round(elapsed_ms, 3),
            audio_duration_seconds=audio_duration,
            estimated_cost_usd=self._estimate_cost(audio_duration, 0.0043),
            ttft_source="estimated",
            raw_response={
                "provider": "deepgram",
                "model": params["model"],
                "http_status": response.status_code,
                "response": payload,
            },
        )

    @staticmethod
    def _extract_deepgram_transcript(payload: dict[str, Any]) -> str:
        try:
            return str(
                payload["results"]["channels"][0]["alternatives"][0]["transcript"]
            ).strip()
        except (KeyError, IndexError, TypeError):
            return ""

    @staticmethod
    def _guess_content_type(suffix: str) -> str:
        mapping = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".mp4": "audio/mp4",
            ".mpeg": "audio/mpeg",
            ".mpga": "audio/mpeg",
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".opus": "audio/ogg",
            ".speex": "audio/ogg",
        }
        return mapping.get(suffix.lower(), "application/octet-stream")

    @staticmethod
    def _estimate_ttft_from_total(total_ms: float) -> float:
        return round(min(max(total_ms * 0.35, 1.0), total_ms), 3)

    @staticmethod
    def _drop_every_nth_word(text: str, n: int) -> str:
        words = text.split()
        if not words:
            return ""
        kept = [word for idx, word in enumerate(words, start=1) if idx % n != 0]
        return " ".join(kept)

    @staticmethod
    def _estimate_cost(audio_duration: float | None, cost_per_minute: float) -> float:
        duration_minutes = (audio_duration or 0.0) / 60.0
        return round(duration_minutes * cost_per_minute, 6)

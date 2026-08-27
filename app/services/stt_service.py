from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from agent_evaluator.app.models.schemas import STTRequest, STTResponse
from agent_evaluator.app.utils.audio_utils import AudioValidationError, get_audio_duration_seconds, validate_audio_file

logger = logging.getLogger(__name__)


class ProviderRequestError(RuntimeError):
    def __init__(self, message: str, error_type: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class STTService:
    """Unified wrapper for multiple STT providers."""

    def __init__(self) -> None:
        self.timeout_seconds = float(os.getenv("STT_HTTP_TIMEOUT_SECONDS", "60"))
        self.max_retries = int(os.getenv("STT_MAX_RETRIES", "1"))
        self.retry_backoff_seconds = float(os.getenv("STT_RETRY_BACKOFF_SECONDS", "0.25"))

    def transcribe(self, request: STTRequest) -> STTResponse:
        logger.info("transcribe.start provider=%s audio_path=%s", request.provider, request.audio_path)
        audio_info = validate_audio_file(request.audio_path)
        audio_path = audio_info["resolved_path"]
        audio_duration = get_audio_duration_seconds(str(audio_path))
        provider = request.provider
        normalized_request = request.model_copy(update={"audio_path": str(audio_path)})

        if provider == "mock_fast":
            response = self._mock_fast(normalized_request, audio_duration, audio_info)
        elif provider == "mock_accurate":
            response = self._mock_accurate(normalized_request, audio_duration, audio_info)
        elif provider == "openai_whisper":
            response = self._transcribe_openai(normalized_request, audio_duration, audio_info)
        elif provider == "deepgram":
            response = self._transcribe_deepgram(normalized_request, audio_duration, audio_info)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        logger.info(
            "transcribe.success provider=%s audio_path=%s total_ms=%s",
            request.provider,
            request.audio_path,
            response.total_processing_time_ms,
        )
        return response

    def classify_error(self, exc: Exception) -> str:
        if isinstance(exc, ProviderRequestError):
            return exc.error_type
        if isinstance(exc, FileNotFoundError):
            return "file_not_found"
        if isinstance(exc, AudioValidationError):
            return "invalid_audio"
        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            if status_code == 401:
                return "auth_error"
            if status_code == 429:
                return "rate_limit"
            if 500 <= status_code < 600:
                return "provider_server_error"
            return "provider_http_error"
        if isinstance(exc, httpx.HTTPError):
            return "provider_network_error"
        if isinstance(exc, ValueError):
            return "invalid_request"
        return "unknown"

    def _mock_fast(
        self,
        request: STTRequest,
        audio_duration: float | None,
        audio_info: dict[str, Any],
    ) -> STTResponse:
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
            raw_response={"mode": "mock_fast", "audio_path": request.audio_path, **audio_info},
        )

    def _mock_accurate(
        self,
        request: STTRequest,
        audio_duration: float | None,
        audio_info: dict[str, Any],
    ) -> STTResponse:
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
            raw_response={"mode": "mock_accurate", "audio_path": request.audio_path, **audio_info},
        )

    def _transcribe_openai(
        self,
        request: STTRequest,
        audio_duration: float | None,
        audio_info: dict[str, Any],
    ) -> STTResponse:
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

        response, payload, elapsed_ms, attempts = self._post_with_retries(
            provider_name="openai",
            request_callable=lambda client: self._call_openai(client, audio_path, headers, data),
        )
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
                "attempts": attempts,
                **audio_info,
            },
        )

    def _transcribe_deepgram(
        self,
        request: STTRequest,
        audio_duration: float | None,
        audio_info: dict[str, Any],
    ) -> STTResponse:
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

        response, payload, elapsed_ms, attempts = self._post_with_retries(
            provider_name="deepgram",
            request_callable=lambda client: self._call_deepgram(client, audio_path, headers, params),
        )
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
                "attempts": attempts,
                **audio_info,
            },
        )

    def _post_with_retries(self, provider_name: str, request_callable: Any) -> tuple[httpx.Response, dict[str, Any], float, int]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = request_callable(client)
                elapsed_ms = (time.perf_counter() - start) * 1000
                response.raise_for_status()
                payload = response.json()
                return response, payload, elapsed_ms, attempt + 1
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "transcribe.retry provider=%s attempt=%s error_type=%s error=%s",
                    provider_name,
                    attempt + 1,
                    self.classify_error(exc),
                    exc,
                )
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
        logger.error(
            "transcribe.failed provider=%s attempts=%s error_type=%s error=%s",
            provider_name,
            self.max_retries + 1,
            self.classify_error(last_error) if last_error else "unknown",
            last_error,
        )
        error_type = self.classify_error(last_error) if last_error else "unknown"
        raise ProviderRequestError(
            f"{provider_name} transcription failed after retries: {last_error}",
            error_type=error_type,
        ) from last_error

    def _call_openai(
        self,
        client: httpx.Client,
        audio_path: Path,
        headers: dict[str, str],
        data: dict[str, Any],
    ) -> httpx.Response:
        with audio_path.open("rb") as audio_file:
            files = {
                "file": (audio_path.name, audio_file, self._guess_content_type(audio_path.suffix)),
            }
            return client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
            )

    def _call_deepgram(
        self,
        client: httpx.Client,
        audio_path: Path,
        headers: dict[str, str],
        params: dict[str, Any],
    ) -> httpx.Response:
        with audio_path.open("rb") as audio_file:
            return client.post(
                "https://api.deepgram.com/v1/listen",
                headers=headers,
                params=params,
                content=audio_file.read(),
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

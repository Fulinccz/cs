from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ProviderName(str, Enum):
    OPENAI = "openai_whisper"
    DEEPGRAM = "deepgram"
    MOCK_FAST = "mock_fast"
    MOCK_ACCURATE = "mock_accurate"


class RankingMode(str, Enum):
    BALANCED = "balanced"
    REALTIME = "realtime"
    ACCURACY = "accuracy"
    BUDGET = "budget"


class AudioSample(BaseModel):
    sample_id: str = Field(..., description="Unique sample id")
    audio_path: str = Field(..., description="Path to audio file")
    ground_truth: str = Field(default="", description="Golden transcription")
    metadata: dict[str, Any] = Field(default_factory=dict)


class STTRequest(BaseModel):
    provider: str
    audio_path: str
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class STTResponse(BaseModel):
    provider: str
    transcript: str
    time_to_first_token_ms: float
    total_processing_time_ms: float
    audio_duration_seconds: float | None = None
    estimated_cost_usd: float = 0.0
    ttft_source: Literal["measured", "estimated"] = "estimated"
    raw_response: dict[str, Any] = Field(default_factory=dict)


class SampleEvaluation(BaseModel):
    sample_id: str
    provider: str
    audio_path: str
    ground_truth: str
    predicted_transcript: str
    status: Literal["success", "error"] = "success"
    error_type: str | None = None
    error_message: str | None = None
    metrics: dict[str, float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderAggregate(BaseModel):
    provider: str
    total_samples: int
    succeeded_samples: int
    failed_samples: int
    aggregate_metrics: dict[str, float]
    rank_score: float


class EvalRunRequest(BaseModel):
    providers: list[str] = Field(
        default_factory=lambda: [ProviderName.MOCK_FAST.value, ProviderName.MOCK_ACCURATE.value]
    )
    dataset_path: str | None = None
    limit: int | None = None
    output_dir: str | None = None
    max_concurrency: int = Field(default=4, ge=1, le=32)
    provider_timeout_seconds: float | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    ranking_mode: RankingMode = RankingMode.BALANCED
    allow_no_ground_truth: bool = False


class EvalRunSummary(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime
    dataset_path: str
    total_samples: int
    total_provider_runs: int
    ranking_mode: RankingMode
    allow_no_ground_truth: bool
    leaderboard: list[ProviderAggregate]
    results_path: str


class EvalRunResponse(BaseModel):
    summary: EvalRunSummary
    samples: list[SampleEvaluation]

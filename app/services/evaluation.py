from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from agent_evaluator.app.models.schemas import (
    AudioSample,
    EvalRunResponse,
    EvalRunSummary,
    ProviderAggregate,
    RankingMode,
    STTRequest,
    SampleEvaluation,
)
from agent_evaluator.app.services.stt_service import STTService
from agent_evaluator.app.utils.io_utils import save_json
from agent_evaluator.app.utils.metrics import accuracy_from_wer, cer, realtime_factor, wer
from agent_evaluator.app.utils.text_metrics import token_f1

logger = logging.getLogger(__name__)


@dataclass
class EvaluationService:
    stt_service: STTService

    def evaluate_sample(
        self,
        provider: str,
        sample: AudioSample,
        allow_no_ground_truth: bool = False,
    ) -> SampleEvaluation:
        try:
            response = self.stt_service.transcribe(
                STTRequest(
                    provider=provider,
                    audio_path=sample.audio_path,
                    metadata={**sample.metadata, "ground_truth": sample.ground_truth},
                )
            )
            metrics = self._build_sample_metrics(
                ground_truth=sample.ground_truth,
                transcript=response.transcript,
                total_processing_time_ms=response.total_processing_time_ms,
                time_to_first_token_ms=response.time_to_first_token_ms,
                estimated_cost_usd=response.estimated_cost_usd,
                audio_duration_seconds=response.audio_duration_seconds,
                allow_no_ground_truth=allow_no_ground_truth,
            )
            return SampleEvaluation(
                sample_id=sample.sample_id,
                provider=provider,
                audio_path=sample.audio_path,
                ground_truth=sample.ground_truth,
                predicted_transcript=response.transcript,
                status="success",
                metrics=metrics,
                metadata={
                    **sample.metadata,
                    "ttft_source": response.ttft_source,
                    "has_ground_truth": bool(sample.ground_truth.strip()),
                },
            )
        except Exception as exc:
            error_type = self.stt_service.classify_error(exc)
            logger.warning(
                "evaluate.sample_failed provider=%s sample_id=%s error_type=%s error=%s",
                provider,
                sample.sample_id,
                error_type,
                exc,
            )
            return SampleEvaluation(
                sample_id=sample.sample_id,
                provider=provider,
                audio_path=sample.audio_path,
                ground_truth=sample.ground_truth,
                predicted_transcript="",
                status="error",
                error_type=error_type,
                error_message=str(exc),
                metrics={
                    "wer": 1.0,
                    "cer": 1.0,
                    "accuracy": 0.0,
                    "proxy_text_score": 0.0,
                    "time_to_first_token_ms": 0.0,
                    "total_processing_time_ms": 0.0,
                    "estimated_cost_usd": 0.0,
                    "realtime_factor": 0.0,
                    "has_ground_truth": 0.0,
                },
                metadata=sample.metadata,
            )

    def evaluate_dataset(
        self,
        providers: list[str],
        samples: list[AudioSample],
        dataset_path: str,
        output_dir: str | Path,
        max_concurrency: int = 4,
        ranking_mode: RankingMode = RankingMode.BALANCED,
        allow_no_ground_truth: bool = False,
    ) -> EvalRunResponse:
        started_at = datetime.utcnow()
        run_id = uuid4().hex[:12]
        sample_results: list[SampleEvaluation] = []
        logger.info(
            "evaluate.run_start run_id=%s providers=%s total_samples=%s ranking_mode=%s max_concurrency=%s",
            run_id,
            providers,
            len(samples),
            ranking_mode.value,
            max_concurrency,
        )

        with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            futures = [
                executor.submit(
                    self.evaluate_sample,
                    provider,
                    sample,
                    allow_no_ground_truth,
                )
                for provider in providers
                for sample in samples
            ]
            for future in as_completed(futures):
                sample_results.append(future.result())

        sample_results.sort(key=lambda row: (row.provider, row.sample_id))
        leaderboard = self._build_leaderboard(providers, sample_results, ranking_mode)
        finished_at = datetime.utcnow()
        results_path = Path(output_dir) / f"stt_eval_run_{run_id}.json"

        summary = EvalRunSummary(
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            dataset_path=dataset_path,
            total_samples=len(samples),
            total_provider_runs=len(providers) * len(samples),
            ranking_mode=ranking_mode,
            allow_no_ground_truth=allow_no_ground_truth,
            leaderboard=leaderboard,
            results_path=str(results_path),
        )
        response = EvalRunResponse(summary=summary, samples=sample_results)
        save_json(results_path, response.model_dump())
        logger.info(
            "evaluate.run_complete run_id=%s results_path=%s failed_rows=%s",
            run_id,
            results_path,
            sum(1 for row in sample_results if row.status == "error"),
        )
        return response

    def _build_leaderboard(
        self,
        providers: list[str],
        sample_results: list[SampleEvaluation],
        ranking_mode: RankingMode,
    ) -> list[ProviderAggregate]:
        leaderboard: list[ProviderAggregate] = []
        for provider in providers:
            provider_rows = [row for row in sample_results if row.provider == provider]
            count = len(provider_rows)
            successful_rows = [row for row in provider_rows if row.status == "success"]
            success_count = len(successful_rows)
            failure_count = count - success_count
            with_ground_truth = [row for row in successful_rows if row.metrics.get("has_ground_truth") == 1.0]
            without_ground_truth = [row for row in successful_rows if row.metrics.get("has_ground_truth") == 0.0]

            metrics = {
                "success_rate": round(success_count / count, 6) if count else 0.0,
                "ground_truth_coverage": round(len(with_ground_truth) / count, 6) if count else 0.0,
                "avg_wer": self._safe_average(with_ground_truth, "wer"),
                "avg_cer": self._safe_average(with_ground_truth, "cer"),
                "avg_accuracy": self._safe_average(with_ground_truth, "accuracy"),
                "avg_proxy_text_score": self._safe_average(successful_rows, "proxy_text_score"),
                "avg_ttft_ms": self._safe_average(successful_rows, "time_to_first_token_ms", 3),
                "p95_ttft_ms": self._percentile(successful_rows, "time_to_first_token_ms", 0.95),
                "p99_ttft_ms": self._percentile(successful_rows, "time_to_first_token_ms", 0.99),
                "avg_total_processing_time_ms": self._safe_average(successful_rows, "total_processing_time_ms", 3),
                "p95_total_processing_time_ms": self._percentile(successful_rows, "total_processing_time_ms", 0.95),
                "p99_total_processing_time_ms": self._percentile(successful_rows, "total_processing_time_ms", 0.99),
                "avg_cost_usd": self._safe_average(successful_rows, "estimated_cost_usd", 6),
                "avg_realtime_factor": self._safe_average(successful_rows, "realtime_factor", 6),
                "no_ground_truth_samples": float(len(without_ground_truth)),
            }
            rank_score = self._rank_score(metrics, ranking_mode)
            leaderboard.append(
                ProviderAggregate(
                    provider=provider,
                    total_samples=count,
                    succeeded_samples=success_count,
                    failed_samples=failure_count,
                    aggregate_metrics=metrics,
                    rank_score=rank_score,
                )
            )
        leaderboard.sort(key=lambda row: row.rank_score, reverse=True)
        return leaderboard

    @staticmethod
    def _build_sample_metrics(
        ground_truth: str,
        transcript: str,
        total_processing_time_ms: float,
        time_to_first_token_ms: float,
        estimated_cost_usd: float,
        audio_duration_seconds: float | None,
        allow_no_ground_truth: bool,
    ) -> dict[str, float]:
        has_ground_truth = bool(ground_truth.strip())
        if has_ground_truth:
            wer_value = wer(ground_truth, transcript)
            cer_value = cer(ground_truth, transcript)
            accuracy = accuracy_from_wer(wer_value)
        elif allow_no_ground_truth:
            wer_value = 0.0
            cer_value = 0.0
            accuracy = 0.0
        else:
            raise ValueError("Ground truth is required unless allow_no_ground_truth=True")

        proxy_score = EvaluationService._proxy_text_score(transcript)
        rtf = realtime_factor(total_processing_time_ms, audio_duration_seconds)
        if has_ground_truth:
            proxy_score = round((proxy_score + token_f1(ground_truth, transcript)) / 2.0, 6)

        return {
            "wer": round(wer_value, 6),
            "cer": round(cer_value, 6),
            "accuracy": round(accuracy, 6),
            "proxy_text_score": round(proxy_score, 6),
            "time_to_first_token_ms": round(time_to_first_token_ms, 3),
            "total_processing_time_ms": round(total_processing_time_ms, 3),
            "estimated_cost_usd": round(estimated_cost_usd, 6),
            "realtime_factor": round(rtf, 6),
            "has_ground_truth": 1.0 if has_ground_truth else 0.0,
        }

    @staticmethod
    def _proxy_text_score(transcript: str) -> float:
        normalized = " ".join(transcript.split())
        if not normalized:
            return 0.0
        words = normalized.split()
        unique_ratio = len(set(words)) / len(words)
        char_score = min(len(normalized) / 40.0, 1.0)
        return round((0.6 * unique_ratio) + (0.4 * char_score), 6)

    @staticmethod
    def _safe_average(rows: list[SampleEvaluation], metric_name: str, digits: int = 6) -> float:
        if not rows:
            return 0.0
        return round(sum(row.metrics[metric_name] for row in rows) / len(rows), digits)

    @staticmethod
    def _percentile(rows: list[SampleEvaluation], metric_name: str, percentile: float, digits: int = 3) -> float:
        if not rows:
            return 0.0
        values = sorted(row.metrics[metric_name] for row in rows)
        if len(values) == 1:
            return round(values[0], digits)
        index = min(len(values) - 1, max(0, int(percentile * len(values)) - 1))
        return round(values[index], digits)

    @staticmethod
    def _rank_score(metrics: dict[str, float], ranking_mode: RankingMode) -> float:
        success_component = metrics["success_rate"]
        accuracy_component = metrics["avg_accuracy"]
        proxy_component = metrics["avg_proxy_text_score"]
        latency_component = max(0.0, 1 - min(metrics["avg_total_processing_time_ms"] / 2000, 1))
        ttft_component = max(0.0, 1 - min(metrics["avg_ttft_ms"] / 1000, 1))
        cost_component = max(0.0, 1 - min(metrics["avg_cost_usd"] * 1000, 1))

        weights = {
            RankingMode.BALANCED: {
                "success": 0.30,
                "accuracy": 0.30,
                "proxy": 0.10,
                "latency": 0.15,
                "ttft": 0.10,
                "cost": 0.05,
            },
            RankingMode.REALTIME: {
                "success": 0.25,
                "accuracy": 0.20,
                "proxy": 0.05,
                "latency": 0.20,
                "ttft": 0.25,
                "cost": 0.05,
            },
            RankingMode.ACCURACY: {
                "success": 0.20,
                "accuracy": 0.45,
                "proxy": 0.15,
                "latency": 0.10,
                "ttft": 0.05,
                "cost": 0.05,
            },
            RankingMode.BUDGET: {
                "success": 0.25,
                "accuracy": 0.20,
                "proxy": 0.10,
                "latency": 0.10,
                "ttft": 0.05,
                "cost": 0.30,
            },
        }[ranking_mode]

        score = (
            (success_component * weights["success"])
            + (accuracy_component * weights["accuracy"])
            + (proxy_component * weights["proxy"])
            + (latency_component * weights["latency"])
            + (ttft_component * weights["ttft"])
            + (cost_component * weights["cost"])
        ) * 100
        return round(score, 4)

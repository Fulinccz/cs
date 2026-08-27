from __future__ import annotations

from fastapi import APIRouter

from agent_evaluator.app.models.schemas import EvalRunRequest, EvalRunResponse, STTRequest, STTResponse
from agent_evaluator.app.services.evaluation import EvaluationService
from agent_evaluator.app.services.stt_service import STTService
from agent_evaluator.app.utils.io_utils import DEFAULT_RESULTS_DIR, load_dataset

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post("/transcribe", response_model=STTResponse)
def transcribe(request: STTRequest) -> STTResponse:
    stt_service = STTService()
    return stt_service.transcribe(request)


@router.post("/run", response_model=EvalRunResponse)
def run_eval(request: EvalRunRequest) -> EvalRunResponse:
    samples, dataset_path = load_dataset(request.dataset_path)
    if request.limit is not None:
        samples = samples[: request.limit]

    stt_service = STTService()
    if request.provider_timeout_seconds is not None:
        stt_service.timeout_seconds = request.provider_timeout_seconds
    if request.max_retries is not None:
        stt_service.max_retries = request.max_retries

    evaluation_service = EvaluationService(stt_service=stt_service)
    return evaluation_service.evaluate_dataset(
        providers=request.providers,
        samples=samples,
        dataset_path=str(dataset_path),
        output_dir=request.output_dir or str(DEFAULT_RESULTS_DIR),
        max_concurrency=request.max_concurrency,
        ranking_mode=request.ranking_mode,
        allow_no_ground_truth=request.allow_no_ground_truth,
    )

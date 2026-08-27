from pathlib import Path

from agent_evaluator.app.models.schemas import RankingMode
from agent_evaluator.app.services.evaluation import EvaluationService
from agent_evaluator.app.services.stt_service import STTService
from agent_evaluator.app.utils.io_utils import load_dataset



def test_full_chain_mock_dataset_exercises_success_and_error_paths() -> None:
    samples, dataset_path = load_dataset('eval/sample_cases/full_chain_mock.json')
    service = EvaluationService(stt_service=STTService())
    result = service.evaluate_dataset(
        providers=['mock_fast', 'mock_accurate'],
        samples=samples,
        dataset_path=str(dataset_path),
        output_dir='eval/results',
        max_concurrency=3,
        ranking_mode=RankingMode.REALTIME,
    )

    assert result.summary.total_samples == 6
    assert result.summary.total_provider_runs == 12
    assert result.summary.ranking_mode == RankingMode.REALTIME
    assert len(result.samples) == 12
    assert any(sample.status == 'error' for sample in result.samples)
    assert any(sample.status == 'success' for sample in result.samples)
    assert any(sample.error_type == 'file_not_found' for sample in result.samples if sample.status == 'error')
    assert all(row.failed_samples >= 1 for row in result.summary.leaderboard)
    assert Path(result.summary.results_path).exists()

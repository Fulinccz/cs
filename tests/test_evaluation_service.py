from agent_evaluator.app.models.schemas import RankingMode
from agent_evaluator.app.services.evaluation import EvaluationService
from agent_evaluator.app.services.stt_service import STTService
from agent_evaluator.app.utils.io_utils import load_dataset



def test_evaluate_dataset_produces_leaderboard_and_status() -> None:
    samples, dataset_path = load_dataset('eval/golden.json')
    service = EvaluationService(stt_service=STTService())
    result = service.evaluate_dataset(
        providers=['mock_fast', 'mock_accurate'],
        samples=samples[:4],
        dataset_path=str(dataset_path),
        output_dir='eval/results',
        max_concurrency=2,
        ranking_mode=RankingMode.BALANCED,
    )

    assert result.summary.total_samples == 4
    assert result.summary.total_provider_runs == 8
    assert result.summary.ranking_mode == RankingMode.BALANCED
    assert len(result.summary.leaderboard) == 2
    assert all(sample.status in {'success', 'error'} for sample in result.samples)
    assert all('success_rate' in row.aggregate_metrics for row in result.summary.leaderboard)
    assert all('p99_total_processing_time_ms' in row.aggregate_metrics for row in result.summary.leaderboard)



def test_no_ground_truth_dataset_can_run_when_enabled() -> None:
    samples, dataset_path = load_dataset('eval/sample_cases/no_ground_truth_mock.json')
    service = EvaluationService(stt_service=STTService())
    result = service.evaluate_dataset(
        providers=['mock_fast'],
        samples=samples,
        dataset_path=str(dataset_path),
        output_dir='eval/results',
        allow_no_ground_truth=True,
        ranking_mode=RankingMode.ACCURACY,
    )

    assert result.summary.allow_no_ground_truth is True
    assert result.summary.ranking_mode == RankingMode.ACCURACY
    assert len(result.samples) == 3
    assert all(sample.status == 'success' for sample in result.samples)
    assert all(sample.metrics['has_ground_truth'] == 0.0 for sample in result.samples)
    assert all('avg_proxy_text_score' in row.aggregate_metrics for row in result.summary.leaderboard)

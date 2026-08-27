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
    )

    assert result.summary.total_samples == 4
    assert result.summary.total_provider_runs == 8
    assert len(result.summary.leaderboard) == 2
    assert all(sample.status in {'success', 'error'} for sample in result.samples)
    assert all('success_rate' in row.aggregate_metrics for row in result.summary.leaderboard)

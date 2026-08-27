from agent_evaluator.app.models.schemas import RankingMode
from agent_evaluator.app.services.evaluation import EvaluationService
from agent_evaluator.app.services.stt_service import STTService
from agent_evaluator.app.utils.io_utils import load_dataset



def test_ranking_modes_produce_valid_scores() -> None:
    samples, dataset_path = load_dataset('eval/golden.json')
    service = EvaluationService(stt_service=STTService())

    balanced = service.evaluate_dataset(
        providers=['mock_fast', 'mock_accurate'],
        samples=samples[:3],
        dataset_path=str(dataset_path),
        output_dir='eval/results',
        ranking_mode=RankingMode.BALANCED,
    )
    realtime = service.evaluate_dataset(
        providers=['mock_fast', 'mock_accurate'],
        samples=samples[:3],
        dataset_path=str(dataset_path),
        output_dir='eval/results',
        ranking_mode=RankingMode.REALTIME,
    )

    assert all(row.rank_score >= 0 for row in balanced.summary.leaderboard)
    assert all(row.rank_score >= 0 for row in realtime.summary.leaderboard)
    assert balanced.summary.ranking_mode == RankingMode.BALANCED
    assert realtime.summary.ranking_mode == RankingMode.REALTIME

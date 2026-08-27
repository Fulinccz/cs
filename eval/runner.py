from __future__ import annotations

import argparse

from app.models.schemas import RankingMode
from app.services.evaluation import EvaluationService
from app.services.stt_service import STTService
from app.utils.io_utils import DEFAULT_RESULTS_DIR, load_dataset



def main() -> None:
    parser = argparse.ArgumentParser(description="Batch run STT evaluation")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["mock_fast", "mock_accurate"],
        help="Providers to benchmark, e.g. mock_fast mock_accurate openai_whisper deepgram",
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument(
        "--ranking-mode",
        choices=[mode.value for mode in RankingMode],
        default=RankingMode.BALANCED.value,
    )
    parser.add_argument("--allow-no-ground-truth", action="store_true")
    args = parser.parse_args()

    samples, dataset_path = load_dataset(args.dataset_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    service = EvaluationService(stt_service=STTService())
    result = service.evaluate_dataset(
        providers=args.providers,
        samples=samples,
        dataset_path=str(dataset_path),
        output_dir=args.output_dir,
        max_concurrency=args.max_concurrency,
        ranking_mode=RankingMode(args.ranking_mode),
        allow_no_ground_truth=args.allow_no_ground_truth,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

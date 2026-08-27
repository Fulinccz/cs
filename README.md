# STT Evaluator

A benchmarking demo to evaluate and compare third-party Speech-to-Text (STT) services for the "Best-in-Class Voice Evaluation Engine" problem.

This repo is intentionally built as a demo, but it is framed the way a real online dictation or voice-input product team would evaluate vendors before launch: not only by transcript quality, but also by latency, reliability, operational cost, and failure isolation.

## Why this exists

For a production voice app, the best STT engine is rarely the one with the single best raw WER on a tiny dataset. In practice, teams care about a balanced decision across:

- **Accuracy**: can the provider preserve the meaning of the utterance?
- **Responsiveness**: does it feel fast enough for real-time dictation UX?
- **Reliability**: how often does it fail, timeout, or degrade?
- **Cost-efficiency**: can the service scale economically?
- **Operational simplicity**: how hard is it to integrate, monitor, and swap later?

This demo focuses on the evaluation part of that problem.

## What it covers

- Unified interface for multiple STT providers
- Entry supports common audio formats directly without local conversion (`wav`, `mp3`, `m4a`, `mp4`, `webm`, `flac`, `ogg`, `opus`, `speex`, `mpeg`, `mpga`)
- Batch evaluation over a dataset of audio files + ground truth
- Accuracy metrics: WER, CER, derived accuracy
- Performance metrics: Time to First Token (TTFT), Total Processing Time, Realtime Factor
- Reliability metrics: success rate, failed samples, p95 latency
- Cost-efficiency tracking via estimated cost per sample
- Comparative leaderboard via API, CLI, and Streamlit UI
- End-to-end mock cases for both success and failure paths

## Scope: what this demo is vs. is not

### Included in this demo

- Provider abstraction layer
- Batch benchmark runner
- Structured result persistence
- Leaderboard aggregation
- Basic dashboard for comparison
- Failure isolation at per-sample level
- Mock fixtures for full-chain validation

### Not yet production-complete

- True streaming TTFT measurement
- Async / concurrent execution engine
- Queue-based job orchestration
- Persistent database / experiment registry
- Alerting and SLO dashboards
- Full security hardening and audit logging
- Online A/B routing or shadow traffic evaluation

That tradeoff is intentional: the current code aims to be small, readable, and interview/demo friendly, while still reflecting realistic production concerns.

## Project Structure

```text
agent_evaluator/
├── app/
│   ├── main.py
│   ├── routers/
│   │   └── eval.py
│   ├── services/
│   │   ├── stt_service.py
│   │   └── evaluation.py
│   ├── models/
│   │   └── schemas.py
│   └── utils/
│       ├── audio_utils.py
│       ├── io_utils.py
│       └── metrics.py
├── eval/
│   ├── runner.py
│   ├── golden.json
│   ├── sample_cases/
│   ├── results/
│   └── sample_audio/
├── tests/
├── ui/
│   └── dashboard.py
├── requirements.txt
└── README.md
```

## Architecture overview

The system is split into four simple layers:

1. **Input / API layer**
   - FastAPI exposes evaluation endpoints.
   - CLI runner supports local batch execution.

2. **Provider abstraction layer**
   - `STTService` normalizes different providers behind one interface.
   - Audio path handling and supported-format validation happen before provider dispatch.

3. **Evaluation layer**
   - `EvaluationService` runs provider x sample comparisons.
   - It computes sample-level metrics and provider-level aggregates.
   - It isolates failures so one broken request does not fail the whole run.

4. **Reporting layer**
   - JSON run artifacts are persisted under `eval/results/`.
   - Streamlit reads those artifacts and renders the leaderboard and per-sample details.

This is a common industry pattern for evaluation tooling: keep provider integration, metric computation, and reporting decoupled so each can evolve independently.

## Quick Start

```bash
cd agent_evaluator
pip install -r requirements.txt
cp .env.example .env
# Edit .env and fill in your real API keys before using real providers.
PYTHONPATH=$(pwd)/.. python3.11 eval/runner.py --providers mock_fast mock_accurate
./run_api.sh
./run_ui.sh
```

## Providers

Currently supported in code:

- `mock_fast`
- `mock_accurate`
- `openai_whisper` (real API call via `OPENAI_API_KEY`)
- `deepgram` (real API call via `DEEPGRAM_API_KEY`)

## Environment Variables

```bash
cp .env.example .env
```

Then edit `.env` locally with your real credentials:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_STT_MODEL=gpt-4o-mini-transcribe
DEEPGRAM_API_KEY=your_deepgram_api_key
DEEPGRAM_STT_MODEL=nova-2
STT_HTTP_TIMEOUT_SECONDS=60
STT_MAX_RETRIES=1
STT_RETRY_BACKOFF_SECONDS=0.25
STT_LOG_LEVEL=INFO
```

Notes:

- `.env` is ignored by Git and should stay local only.
- `.env.example` is the committed template and must not contain real secrets.
- You can still use shell `export` commands if you prefer, but keeping secrets in local `.env` is the recommended workflow for this repo.

## Dataset and mock samples

- Demo dataset includes multiple mock audio entries across `wav`, `mp3`, `m4a`, `webm`, `flac`, and `ogg` paths.
- `eval/sample_cases/full_chain_mock.json` is intended for end-to-end validation.
- That full-chain case intentionally includes a missing audio file to verify failure isolation.
- For the demo, several files are lightweight mock fixtures to exercise API input handling, aggregation, and leaderboard flows.
- In a real benchmark program, this dataset would be expanded with many more clips and richer metadata.

### Recommended dataset metadata in real projects

In industry, benchmark datasets usually carry more than just `audio_path` and `ground_truth`. Useful dimensions include:

- `language`
- `accent`
- `domain` or `scenario`
- `noise_level`
- `speaker_count`
- `duration_bucket`
- `contains_numbers`
- `contains_named_entities`
- `source_channel` (phone, mic, browser, upload)

These slices matter because a provider that wins globally may still underperform for the actual product traffic mix.

## Current evaluation output

### Per sample

Each sample records:

- `status` / `error_message`
- `wer`, `cer`, `accuracy`
- `time_to_first_token_ms`, `total_processing_time_ms`
- `estimated_cost_usd`, `realtime_factor`
- provider metadata such as `ttft_source`

### Per provider

Each provider leaderboard row records:

- `success_rate`
- `avg_accuracy`, `avg_wer`, `avg_cer`
- `avg_ttft_ms`, `p95_ttft_ms`
- `avg_total_processing_time_ms`, `p95_total_processing_time_ms`
- `avg_cost_usd`, `avg_realtime_factor`
- `rank_score`
- `succeeded_samples`, `failed_samples`

## How the ranking works

The current `rank_score` is a compact composite score that rewards:

- higher success rate
- higher accuracy
- lower total latency
- lower TTFT
- lower estimated cost

This is a practical demo choice because real product teams typically do not use a single raw metric to make vendor decisions.

### Why composite ranking is industry-aligned

In real deployments, a provider with slightly better WER can still be a worse product choice if it has:

- much slower first response
- unstable tail latency
- high timeout rate
- much worse unit economics

So the leaderboard intentionally reflects a **multi-objective tradeoff**, which is closer to how platform and product teams evaluate vendors.

### What a production system would usually add

A more mature ranking system would typically include:

- configurable weights by product mode (`realtime`, `accuracy_first`, `budget_first`)
- separate hard guards, e.g. `success_rate >= 99%`
- per-segment leaderboards by language / noise / duration
- business-specific metrics such as number accuracy or entity recall

## Notes on real providers

- OpenAI endpoint used here: `/v1/audio/transcriptions`
- Deepgram endpoint used here: `/v1/listen`
- TTFT is currently **estimated** from total HTTP round-trip time for non-streaming requests.
- Estimated cost is based on configured per-minute assumptions in code, not provider billing exports.
- Multi-format support is handled at the API input layer; the current local duration extraction is still most accurate for `.wav` files.

### Real-world caveats

If this were moving toward production, teams would usually address the following gaps:

1. **True TTFT measurement**
   - Use streaming APIs when available.
   - Measure the timestamp of the first token/chunk instead of estimating it.

2. **More accurate cost accounting**
   - Pull costs from billing exports or a provider pricing service.
   - Track effective cost per successful minute and per correct word.

3. **More realistic audio handling**
   - Use `ffprobe`/`ffmpeg` or a media library for cross-format duration checks.
   - Add validation for corrupted or truncated uploads.

4. **More robust provider execution**
   - Add retry policies, circuit breaking, and rate-limit handling.
   - Use async concurrency and bounded worker pools.

## API

### Transcribe one sample

```bash
curl -X POST http://127.0.0.1:8000/eval/transcribe \
  -H 'Content-Type: application/json' \
  -d '{
    "provider": "mock_fast",
    "audio_path": "eval/sample_audio/demo_1.wav",
    "metadata": {"ground_truth": "hello world this is a noisy dictation sample"}
  }'
```

### Run a benchmark

```bash
curl -X POST http://127.0.0.1:8000/eval/run \
  -H 'Content-Type: application/json' \
  -d '{
    "providers": ["mock_fast", "mock_accurate"],
    "dataset_path": "eval/golden.json"
  }'
```

## Streamlit dashboard

The current dashboard is intentionally simple but useful for demoing core decisions:

- provider leaderboard table
- accuracy vs. latency visualization
- cost vs. rank-score comparison
- per-sample filtering by provider and status
- JSON inspection for run summaries

For a real internal tool, this would typically evolve into:

- saved experiment comparison
- richer charts for tail latency and score distributions
- slice filters by language, scenario, and noise level
- direct links to raw provider outputs and error traces

## Reliability and operational considerations

Even for a demo, the evaluation flow should reflect real operational thinking.

### What is already reflected in code

- per-sample failure isolation
- explicit error capture in results
- provider-level success/failure aggregation
- persisted artifacts for later inspection

### What teams usually add before launch

- request IDs and trace IDs in every result row
- structured logs for provider requests and failures
- retry metadata (`attempt_count`, `final_error_type`)
- timeout policies per provider
- p95 and p99 dashboards in observability tools
- background job execution instead of synchronous API blocking

## Security and privacy considerations

For a real voice product, STT benchmarking is not just a model-selection problem; it is also a data-handling problem.

Typical production considerations include:

- do not commit real API keys or secrets
- keep audio samples out of public repos unless they are licensed demo assets
- define data retention rules for uploaded audio and transcripts
- classify whether audio may contain PII or sensitive user data
- encrypt stored artifacts where appropriate
- redact transcripts in logs if necessary
- separate test/demo credentials from production credentials

## Recommended roadmap toward production

If this demo were expanded into a real internal evaluation platform, a practical roadmap would be:

### Phase 1: stronger benchmark core

- async / concurrent provider execution
- retries and per-provider timeout settings
- more datasets and richer metadata slices
- better cross-format media inspection
- configurable score weights

### Phase 2: operational maturity

- persistent run store (database or object store index)
- experiment comparison pages
- queue-based benchmark jobs
- better observability and tracing
- provider usage / cost dashboards

### Phase 3: online decision support

- shadow traffic evaluation
- fallback routing policies
- per-segment vendor recommendations
- continuous regression monitoring on new provider/model versions

## Suggested interview/demo talking points

If you are presenting this as a demo for a production-minded app, a strong framing is:

> This demo focuses on the vendor-evaluation layer of a speech product. Instead of optimizing only for WER, it evaluates the tradeoff among accuracy, latency, reliability, and cost, because those are the real dimensions that determine whether an STT provider is usable in a customer-facing dictation experience.

You can also emphasize:

- the provider abstraction makes vendor swapping easier
- the dataset format is extensible for segmented analysis
- the leaderboard reflects business tradeoffs, not just research metrics
- failure isolation is already modeled, which matters in production systems

## Demo-oriented next steps

- Add async/concurrent execution for larger benchmark batches
- Add more datasets and slice analysis by noise/domain/language
- Add no-ground-truth proxy metrics such as consensus-based scoring
- Add true streaming TTFT when provider streaming APIs are used
- Add database-backed experiment history and result comparison

## Tests

All tests are consolidated under `agent_evaluator/tests/`.

```bash
cd agent_evaluator
pytest tests -q
```
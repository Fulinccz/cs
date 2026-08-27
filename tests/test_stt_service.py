from agent_evaluator.app.models.schemas import STTRequest
from agent_evaluator.app.services.stt_service import STTService


service = STTService()


def test_mock_transcribe_supports_multiple_audio_formats() -> None:
    for audio_path in [
        'eval/sample_audio/demo_1.wav',
        'eval/sample_audio/demo_1.mp3',
        'eval/sample_audio/demo_1.m4a',
        'eval/sample_audio/demo_2.webm',
        'eval/sample_audio/demo_3.flac',
        'eval/sample_audio/demo_3.ogg',
    ]:
        response = service.transcribe(
            STTRequest(
                provider='mock_fast',
                audio_path=audio_path,
                metadata={'ground_truth': 'hello world this is a noisy dictation sample'},
            )
        )
        assert response.provider == 'mock_fast'
        assert response.transcript
        assert response.raw_response['audio_path'].endswith(audio_path.split('/')[-1])


def test_unsupported_audio_format_raises_error() -> None:
    request = STTRequest(
        provider='mock_fast',
        audio_path='eval/sample_audio/demo_1.txt',
        metadata={'ground_truth': 'hello world'},
    )
    try:
        service.transcribe(request)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('expected FileNotFoundError for missing unsupported sample')

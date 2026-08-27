from agent_evaluator.app.utils.audio_utils import is_supported_audio_format, resolve_audio_path


def test_supported_audio_extensions() -> None:
    assert is_supported_audio_format('eval/sample_audio/demo_1.wav')
    assert is_supported_audio_format('eval/sample_audio/demo_1.mp3')
    assert is_supported_audio_format('eval/sample_audio/demo_1.m4a')
    assert is_supported_audio_format('eval/sample_audio/demo_2.webm')
    assert is_supported_audio_format('eval/sample_audio/demo_3.flac')
    assert is_supported_audio_format('eval/sample_audio/demo_3.ogg')
    assert not is_supported_audio_format('eval/sample_audio/demo_1.txt')


def test_resolve_audio_path_returns_absolute_path() -> None:
    resolved = resolve_audio_path('eval/sample_audio/demo_1.wav')
    assert resolved.is_absolute()
    assert resolved.name == 'demo_1.wav'

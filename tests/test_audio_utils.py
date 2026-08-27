from pathlib import Path

from agent_evaluator.app.utils.audio_utils import (
    AudioValidationError,
    get_audio_duration_seconds,
    is_supported_audio_format,
    resolve_audio_path,
    validate_audio_file,
)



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



def test_validate_audio_file_returns_metadata() -> None:
    metadata = validate_audio_file('eval/sample_audio/demo_1.wav')
    assert metadata['format'] == 'wav'
    assert metadata['size_bytes'] > 0
    assert isinstance(metadata['resolved_path'], Path)



def test_validate_audio_file_rejects_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / 'empty.wav'
    empty_file.write_bytes(b'')
    try:
        validate_audio_file(str(empty_file))
    except AudioValidationError:
        pass
    else:
        raise AssertionError('expected AudioValidationError for empty file')



def test_get_audio_duration_for_wav() -> None:
    duration = get_audio_duration_seconds('eval/sample_audio/demo_1.wav')
    assert duration is None or duration > 0

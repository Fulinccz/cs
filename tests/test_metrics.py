from agent_evaluator.app.utils.metrics import accuracy_from_wer, cer, realtime_factor, wer


def test_wer_exact_match() -> None:
    assert wer('hello world', 'hello world') == 0.0
    assert accuracy_from_wer(0.0) == 1.0


def test_wer_non_zero() -> None:
    assert wer('the capital of france is paris', 'the capital of france paris') > 0.0


def test_cer_non_zero() -> None:
    assert cer('paris', 'pairs') > 0.0


def test_realtime_factor() -> None:
    assert realtime_factor(500.0, 2.0) == 0.25

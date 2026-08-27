from agent_evaluator.app.utils.text_metrics import exact_match, token_f1


def test_exact_match_normalized() -> None:
    assert exact_match("Paris", "paris") == 1.0
    assert exact_match("Paris!", "paris") == 1.0


def test_token_f1() -> None:
    assert token_f1("the capital of france is paris", "paris") > 0
    assert token_f1("", "") == 1.0
    assert token_f1("abc", "xyz") == 0.0

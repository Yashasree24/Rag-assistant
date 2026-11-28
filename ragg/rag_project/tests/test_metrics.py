from app.evaluation.answer_metrics import exact_match, token_f1
from app.evaluation.retrieval_metrics import evaluate_ranking


def test_retrieval_metrics():
    metrics = evaluate_ranking(["d2", "d1"], ["d1"], 2)
    assert metrics["recall@2"] == 1
    assert metrics["precision@2"] == .5
    assert metrics["mrr"] == .5


def test_answer_metrics():
    assert exact_match("The answer!", "the answer") == 1
    assert 0 < token_f1("alpha beta", "beta gamma") < 1

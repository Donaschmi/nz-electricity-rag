from emrag.evaluation import EvalQuestion, aggregate, check_thresholds, score_question
from emrag.models import Chunk, Hit


def hit(doc_id, score=0.8, access=("public",)):
    c = Chunk(f"{doc_id}__0000", doc_id, 0, "t", "T", "", "u", access, "h")
    return Hit(c, 0.1, score)


def test_rank_and_hit():
    q = EvalQuestion("q1", "?", expected=("b",))
    r = score_question(q, [hit("a"), hit("a"), hit("b")], min_score=0.5)
    assert r.retrieved_docs == ["a", "b"]  # deduped by document
    assert r.hit and r.reciprocal_rank == 0.5 and r.recall == 1.0
    assert r.abstention_correct


def test_unanswerable_should_abstain():
    q = EvalQuestion("q2", "?", expected=())
    assert score_question(q, [hit("a", 0.3)], min_score=0.5).abstention_correct
    assert not score_question(q, [hit("a", 0.9)], min_score=0.5).abstention_correct


def test_leakage_counted():
    q = EvalQuestion("q3", "?", expected=("a",), groups=())
    r = score_question(q, [hit("a"), hit("s", access=("staff",))], min_score=0.5)
    assert r.leaked == 1


def test_aggregate_and_thresholds():
    qs = [
        EvalQuestion("a", "?", ("x",)),
        EvalQuestion("b", "?", ("y",)),
        EvalQuestion("c", "?", ()),
    ]
    rs = [
        score_question(qs[0], [hit("x")], 0.5),
        score_question(qs[1], [hit("z"), hit("y")], 0.5),
        score_question(qs[2], [hit("z", 0.2)], 0.5),
    ]
    m = aggregate(rs, qs)
    assert m["hit_rate"] == 1.0 and m["mrr"] == 0.75 and m["leakage"] == 0
    assert check_thresholds(m, {"hit_rate": 0.8, "mrr": 0.8, "max_leakage": 0}) == [
        "mrr=0.75 < 0.8"
    ]


def test_question_set_references_real_documents():
    """Guard against typos in eval/questions.yaml: every expected doc must exist."""
    from pathlib import Path

    from emrag.evaluation import load_questions
    from emrag.sources import load_sources
    from emrag.sync import load_documents

    root = Path(__file__).parent.parent
    ids = {
        d.doc_id
        for d in load_documents(load_sources(root / "sources.yaml"), root / "data/snapshot")
    }
    questions, _ = load_questions(root / "eval/questions.yaml")
    missing = {e for q in questions for e in q.expected} - ids
    assert not missing


def test_weighted_rrf():
    from emrag.stores.base import rrf_fuse

    plain = rrf_fuse([["a", "b"], ["b", "a"]])
    assert plain["a"] == plain["b"]
    weighted = rrf_fuse([["a", "b"], ["b", "a"]], weights=[2.0, 1.0])
    assert weighted["a"] > weighted["b"]

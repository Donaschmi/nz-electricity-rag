import pytest

from emrag.answer import answer_question
from emrag.llm import NO_ANSWER, ExtractiveLLM
from emrag.retrieve import Retriever
from emrag.sync import sync
from tests.conftest import make_doc


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply


@pytest.fixture
def retriever(store, embedder):
    sync(
        [
            make_doc("spot", {"Prices": "Spot prices are set for every half hour trading period."}),
            make_doc(
                "hedge", {"Hedges": "Retailers buy hedge contracts to manage spot price risk."}
            ),
        ],
        store,
        embedder,
    )
    return Retriever(store, embedder)


def test_cited_answer_lists_only_cited_sources(retriever):
    llm = FakeLLM("Prices are set each half hour [1].")
    ans = answer_question("spot prices half hour", retriever, llm, min_score=0.1)
    assert not ans.abstained
    assert [s.number for s in ans.sources] == [1]
    assert ans.sources[0].url.startswith("https://example.test/")
    assert "Sources:" in ans.render()


def test_low_similarity_declines_without_calling_llm(retriever):
    llm = FakeLLM("should not be called [1]")
    ans = answer_question("recipe for chocolate cake", retriever, llm, min_score=0.9)
    assert ans.abstained and llm.calls == 0
    assert "similarity" in ans.reason


def test_model_saying_insufficient_context_is_a_decline(retriever):
    ans = answer_question("spot prices", retriever, FakeLLM(NO_ANSWER), min_score=0.1)
    assert ans.abstained and "no answer" in ans.reason


def test_answer_without_valid_citations_is_rejected(retriever):
    for reply in ("Prices are set hourly.", "Prices are set hourly [7]."):
        ans = answer_question("spot prices", retriever, FakeLLM(reply), min_score=0.1)
        assert ans.abstained and "citations" in ans.reason


def test_extractive_mode_produces_cited_answer(retriever):
    ans = answer_question(
        "Why do retailers buy hedge contracts?", retriever, ExtractiveLLM(), min_score=0.1
    )
    assert not ans.abstained
    assert ans.sources and ans.sources[0].title == "Hedge"


def test_extractive_mode_declines_when_no_sentence_matches(retriever):
    ans = answer_question(
        "When is the price spike flag raised?", retriever, ExtractiveLLM(), min_score=0.0
    )
    assert ans.abstained and "no answer" in ans.reason

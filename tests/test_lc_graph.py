from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from scoped_rag.answer.providers import FakeProvider
from scoped_rag.lc.graph import answer_with_graph
from scoped_rag.rerank.fake import FakeReranker


def test_answers_on_the_first_step_when_something_is_close(store, embedder):
    answer, trace = answer_with_graph(
        store, embedder, FakeProvider(),
        asker="u:alice", question="彈性上下班區間是多久", k=10, max_distance=1.2,
    )
    assert trace == ["vector"]
    assert not answer.refused
    assert answer.citations
    assert set(answer.citations) <= {h.chunk_id for h in answer.used}


def test_climbs_the_whole_ladder_then_refuses(store, embedder):
    answer, trace = answer_with_graph(
        store, embedder, FakeProvider(),
        asker="u:alice", question="育嬰假多久", k=10, max_distance=0.0,
    )
    assert trace == ["vector", "hybrid"], "no re-ranker given, so its step is skipped"
    assert answer.refused
    assert answer.retrieved, "the rows were readable; they were just not close enough"


def test_a_later_step_can_answer(store, embedder):
    answer, trace = answer_with_graph(
        store, embedder, FakeProvider(),
        asker="u:alice", question="育嬰假多久", k=10,
        max_distance=0.0, reranker=FakeReranker(), min_rerank=0.0,
    )
    assert trace == ["vector", "hybrid", "hybrid+rerank"]
    assert not answer.refused


def test_no_step_reaches_a_forbidden_document(store, embedder):
    answer, _ = answer_with_graph(
        store, embedder, FakeProvider(),
        asker="u:alice", question="經理級年度調薪區間", k=20,
        max_distance=0.0, reranker=FakeReranker(), min_rerank=2.0,
    )
    assert answer.refused
    assert "salary" not in {h.document_id for h in answer.retrieved}

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from scoped_rag.lc.retriever import ScopedRetriever, to_document, to_hit
from scoped_rag.rerank.fake import FakeReranker
from scoped_rag.retrieve.search import MODES, Hit, retrieve

SALARY_Q = "經理級年度調薪區間"


def _doc_ids(docs) -> set[str]:
    return {d.metadata["document_id"] for d in docs}


def test_scope_follows_the_bound_asker(store, embedder):
    alice = ScopedRetriever(store=store, embedder=embedder, asker="u:alice", k=20)
    bob = ScopedRetriever(store=store, embedder=embedder, asker="u:bob", k=20)
    assert "salary" not in _doc_ids(alice.invoke(SALARY_Q))
    assert "salary" in _doc_ids(bob.invoke(SALARY_Q))


def test_invoke_kwargs_cannot_change_the_asker(store, embedder):
    """Identity is fixed at construction. Whatever LangChain does with extra invoke
    kwargs -- drop them or reject them -- it must never widen the scope."""
    alice = ScopedRetriever(store=store, embedder=embedder, asker="u:alice", k=20)
    try:
        docs = alice.invoke(SALARY_Q, asker="u:root")
    except TypeError:
        return
    assert "salary" not in _doc_ids(docs)


def test_as_a_tool_the_model_can_only_supply_the_query(store, embedder):
    from langchain_core.tools import create_retriever_tool

    retriever = ScopedRetriever(store=store, embedder=embedder, asker="u:alice")
    tool = create_retriever_tool(retriever, "search_docs", "搜尋公司文件")
    assert set(tool.args) == {"query"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rerank", [False, True])
def test_same_ranking_as_the_native_path(store, embedder, mode, rerank):
    reranker = FakeReranker() if rerank else None
    native = retrieve(
        store, embedder, asker="u:bob", query="彈性上下班區間", k=5, mode=mode, reranker=reranker
    )
    wrapped = ScopedRetriever(
        store=store, embedder=embedder, asker="u:bob", k=5, mode=mode, reranker=reranker
    ).invoke("彈性上下班區間")
    assert [d.metadata["chunk_id"] for d in wrapped] == [h.chunk_id for h in native]


def test_hit_survives_the_round_trip():
    hit = Hit("leave:0", "leave", "育嬰假規定", "內文", 0.25, keyword=1.5, fused=None, rerank=0.5)
    assert to_hit(to_document(hit)) == hit


def test_an_unknown_mode_fails_loudly(store, embedder):
    retriever = ScopedRetriever(store=store, embedder=embedder, asker="u:bob", mode="nope")
    with pytest.raises(ValueError):
        retriever.invoke("育嬰假")

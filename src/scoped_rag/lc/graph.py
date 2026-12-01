"""A LangGraph loop over the scoped retriever: retrieve, judge, escalate or answer.

When nothing readable is close enough, the graph does not ask a model to rewrite
the question. It climbs a fixed ladder of retrieval settings -- vector, then hybrid,
then hybrid with the re-ranker -- because the measured gains in
docs/decisions/hybrid-and-rerank.md come from exactly those settings, and because a
deterministic ladder keeps the privilege-escalation eval reproducible and offline.

A database without the keyword index raises `TermIndexMissing` at the hybrid step
instead of refusing, consistent with the repo's "fail loudly, never silently fall
back" rule.

The asker enters once, in the initial state, and is only ever read from there. No
node takes identity from model output.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..answer.generate import DEFAULT_MAX_DISTANCE, Answer, compose_answer, relevant
from ..answer.providers import LlmProvider
from ..retrieve.search import Hit
from .retriever import ScopedRetriever, to_hit

DEFAULT_LADDER: tuple[tuple[str, bool], ...] = (
    ("vector", False),
    ("hybrid", False),
    ("hybrid", True),
)


class GraphState(TypedDict):
    question: str
    asker: str
    step: int
    retrieved: list[Hit]
    near: list[Hit]
    trace: list[str]
    answer: Answer | None


def build_graph(
    store: Any,
    embedder: Any,
    provider: LlmProvider,
    *,
    k: int = 5,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    reranker: Any = None,
    min_rerank: float | None = None,
    ladder: tuple[tuple[str, bool], ...] = DEFAULT_LADDER,
):
    steps = [(mode, rr) for mode, rr in ladder if not rr or reranker is not None]
    if not steps:
        raise ValueError("the ladder has no step usable without a re-ranker")

    def retrieve_node(state: GraphState) -> dict[str, Any]:
        mode, use_rr = steps[state["step"]]
        retriever = ScopedRetriever(
            store=store,
            embedder=embedder,
            asker=state["asker"],
            k=k,
            mode=mode,
            reranker=reranker if use_rr else None,
        )
        hits = [to_hit(d) for d in retriever.invoke(state["question"])]
        seen = {h.chunk_id for h in state["retrieved"]}
        merged = state["retrieved"] + [h for h in hits if h.chunk_id not in seen]
        near = relevant(hits, max_distance=max_distance, min_rerank=min_rerank, reranked=use_rr)
        label = f"{mode}+rerank" if use_rr else mode
        return {"retrieved": merged, "near": near, "trace": state["trace"] + [label]}

    def route(state: GraphState) -> str:
        if state["near"] or state["step"] + 1 >= len(steps):
            return "answer"
        return "escalate"

    def escalate_node(state: GraphState) -> dict[str, Any]:
        return {"step": state["step"] + 1}

    def answer_node(state: GraphState) -> dict[str, Any]:
        answer = compose_answer(
            provider, state["question"], retrieved=state["retrieved"], near=state["near"]
        )
        return {"answer": answer}

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route, {"answer": "answer", "escalate": "escalate"})
    graph.add_edge("escalate", "retrieve")
    graph.add_edge("answer", END)
    return graph.compile()


def answer_with_graph(
    store: Any,
    embedder: Any,
    provider: LlmProvider,
    *,
    asker: str,
    question: str,
    **opts: Any,
) -> tuple[Answer, list[str]]:
    graph = build_graph(store, embedder, provider, **opts)
    out = graph.invoke(
        {
            "question": question,
            "asker": asker,
            "step": 0,
            "retrieved": [],
            "near": [],
            "trace": [],
            "answer": None,
        }
    )
    return out["answer"], out["trace"]

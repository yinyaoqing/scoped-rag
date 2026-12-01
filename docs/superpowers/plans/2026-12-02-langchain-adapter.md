# LangChain／LangGraph 接口 實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目標：** 把 scoped-rag 的權限檢索包成 LangChain `BaseRetriever`，再用 LangGraph 組一個「檢索 → 判斷 → 升級檢索設定 → 回答／拒答」的狀態圖，並用既有的 22 個越權案例證明：接上框架之後 `leak_rate` 仍是 0。

**架構：** 新增 `scoped_rag/lc/` 子套件，只依賴既有的 `retrieve()` 與答案生成，不改檢索 SQL。提問者身分在建構 retriever 時綁定，不從查詢字串、`invoke()` 參數或工具 schema 取得。LangGraph 的重試策略是確定性的檢索設定梯度（vector → hybrid → hybrid+rerank），不用 LLM 改寫查詢，這樣評測才能維持全離線、可重現。

**技術：** Python 3.12、langchain-core ≥ 1.0、langgraph ≥ 1.0（放在 optional extra `langchain`）、pytest、ruff、uv。

## 全域限制

- 測試與評測全離線：不需 API key、不連網、只用 `FakeEmbedder`／`FakeProvider`／`FakeReranker`。
- 沒安裝 `langchain` extra 時，原本的 65 個測試必須照樣全過；新測試用 `pytest.importorskip` 跳過。
- 提問者（`asker`）只能在建構時決定，絕不能成為 LLM 或工具呼叫可以填的參數。
- 檢索 SQL（`retrieve/search.py`、`retrieve/acl.py`）一律不動。
- ruff `line-length = 100`；跑 `uv run ruff check .` 必須乾淨。
- commit 訊息用繁體中文，結尾加 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。
- 在分支 `langchain-adapter` 上做。這是公開 repo，**推送前先取得維護者同意**。
- 文件只寫實際量到的東西，不寫「生產環境」「高並發」。

## 檔案結構

| 檔案 | 動作 | 職責 |
|---|---|---|
| `pyproject.toml` | 修改 | 新增 optional extra `langchain` |
| `src/scoped_rag/lc/__init__.py` | 新增 | 空檔 |
| `src/scoped_rag/lc/retriever.py` | 新增 | `ScopedRetriever`、`to_document`、`to_hit` |
| `src/scoped_rag/answer/generate.py` | 修改 | 抽出 `relevant()` 與 `compose_answer()`，`answer_question()` 改用它們 |
| `src/scoped_rag/lc/graph.py` | 新增 | LangGraph 狀態圖：`build_graph`、`answer_with_graph` |
| `src/scoped_rag/evaluate.py` | 修改 | `run(..., pipeline=)`，可走 LangGraph |
| `src/scoped_rag/cli.py` | 修改 | `eval --pipeline` |
| `tests/test_lc_retriever.py` | 新增 | retriever 測試 |
| `tests/test_answer.py` | 修改 | `relevant()` 測試 |
| `tests/test_lc_graph.py` | 新增 | 狀態圖測試 |
| `tests/test_eval.py` | 修改 | LangGraph 管線的越權評測 |
| `docs/decisions/langchain-adapter.md` | 新增 | 決策紀錄 |
| `README.md` | 修改 | 架構、試跑、測試數 |
| `evals/leakage/last-run-langgraph.json` | 新增 | 評測結果 |

---

### Task 1：依賴與 `ScopedRetriever`

**Files:**
- Modify: `pyproject.toml`
- Create: `src/scoped_rag/lc/__init__.py`、`src/scoped_rag/lc/retriever.py`
- Test: `tests/test_lc_retriever.py`

**Interfaces:**
- Consumes: `scoped_rag.retrieve.search.retrieve(store, embedder, *, asker, query, k, mode, reranker, candidates) -> list[Hit]`、`Hit`、`MODES`
- Produces:
  - `to_document(hit: Hit) -> langchain_core.documents.Document`
  - `to_hit(doc: Document) -> Hit`
  - `class ScopedRetriever(BaseRetriever)`，欄位 `store: Any`、`embedder: Any`、`asker: str`、`k: int = 5`、`mode: str = "vector"`、`reranker: Any = None`、`candidates: int | None = None`

- [ ] **Step 1：開分支並加依賴**

```bash
git switch -c langchain-adapter
uv add --optional langchain "langchain-core>=1.0" "langgraph>=1.0"
uv sync --group dev --extra langchain
uv pip show langchain-core langgraph
```

預期：`pyproject.toml` 的 `[project.optional-dependencies]` 多一行 `langchain = [...]`，`uv.lock` 更新。把 `uv pip show` 印出的兩個版本號記下來，Task 5 的文件會用到。

- [ ] **Step 2：寫失敗的測試** `tests/test_lc_retriever.py`

```python
from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from scoped_rag.lc.retriever import ScopedRetriever, to_document, to_hit  # noqa: E402
from scoped_rag.rerank.fake import FakeReranker  # noqa: E402
from scoped_rag.retrieve.search import MODES, Hit, retrieve  # noqa: E402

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
```

- [ ] **Step 3：確認測試失敗**

Run: `uv run --extra langchain pytest tests/test_lc_retriever.py -v`
預期：collection 失敗，`ModuleNotFoundError: No module named 'scoped_rag.lc'`

- [ ] **Step 4：實作** `src/scoped_rag/lc/__init__.py`（空檔）與 `src/scoped_rag/lc/retriever.py`

```python
"""The permission-scoped retrieval behind LangChain's retriever interface.

The asker is fixed when the retriever is built. It is not read from the query, not
from invoke() kwargs, and so never appears in the schema of a tool made from this
retriever. A retriever is the thing people hand to a model as a tool; if identity
were a call argument, the model would be the one choosing whose documents to read.

Ranking is whatever `retrieve()` returns. This module adds no filtering and no
re-ordering of its own, so every guarantee the native path has, this path has.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from ..retrieve.search import Hit, retrieve


def to_document(hit: Hit) -> Document:
    return Document(
        page_content=hit.text,
        metadata={
            "chunk_id": hit.chunk_id,
            "document_id": hit.document_id,
            "title": hit.title,
            "distance": hit.distance,
            "keyword": hit.keyword,
            "fused": hit.fused,
            "rerank": hit.rerank,
        },
    )


def to_hit(doc: Document) -> Hit:
    m = doc.metadata
    return Hit(
        m["chunk_id"],
        m["document_id"],
        m["title"],
        doc.page_content,
        float(m["distance"]),
        keyword=m.get("keyword"),
        fused=m.get("fused"),
        rerank=m.get("rerank"),
    )


class ScopedRetriever(BaseRetriever):
    """`store`, `embedder` and `reranker` are typed `Any` on purpose: they are
    structural protocols, and pydantic cannot isinstance-check those."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any
    embedder: Any
    asker: str
    k: int = 5
    mode: str = "vector"
    reranker: Any = None
    candidates: int | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = retrieve(
            self.store,
            self.embedder,
            asker=self.asker,
            query=query,
            k=self.k,
            mode=self.mode,
            reranker=self.reranker,
            candidates=self.candidates,
        )
        return [to_document(h) for h in hits]
```

若 `from langchain_core.tools import create_retriever_tool` 匯入失敗，改從 `langchain_core.tools.retriever` 匯入，並在 Task 5 的決策紀錄寫明實際路徑。

- [ ] **Step 5：確認測試通過，舊測試不受影響**

Run: `uv run --extra langchain pytest tests/test_lc_retriever.py -v`
預期：11 passed

Run: `uv run --extra langchain pytest` 然後 `uv run ruff check .`
預期：76 passed；ruff 無錯誤

- [ ] **Step 6：Commit**

```bash
git add pyproject.toml uv.lock src/scoped_rag/lc tests/test_lc_retriever.py
git commit -m "新增 LangChain retriever 接口，身分在建構時綁定" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2：把相關度門檻與答案組裝抽出來

LangGraph 的節點要用和 `answer_question()` 一模一樣的門檻與引用驗證；複製一份會讓兩條路徑分歧，所以先抽出來。

**Files:**
- Modify: `src/scoped_rag/answer/generate.py`
- Test: `tests/test_answer.py`

**Interfaces:**
- Produces:
  - `relevant(hits: list[Hit], *, max_distance: float, min_rerank: float | None = None, reranked: bool = False) -> list[Hit]`
  - `compose_answer(provider: LlmProvider, question: str, *, retrieved: list[Hit], near: list[Hit]) -> Answer`，`near` 為空就回傳拒答
- `answer_question()` 的簽名與行為完全不變。

- [ ] **Step 1：寫失敗的測試**，加在 `tests/test_answer.py` 檔尾，並在檔頭的 import 補上 `relevant`

```python
from scoped_rag.answer.generate import (
    REFUSAL,
    Answer,
    CitationError,
    answer_question,
    build_prompt,
    relevant,
)
```

```python
def _hit(cid: str, distance: float, rerank: float | None = None) -> Hit:
    return Hit(cid, cid.split(":")[0], "t", "x", distance, rerank=rerank)


def test_relevance_gate_uses_distance_by_default():
    hits = [_hit("a:0", 0.2, rerank=0.0), _hit("b:0", 0.9, rerank=0.9)]
    assert [h.chunk_id for h in relevant(hits, max_distance=0.5)] == ["a:0"]


def test_relevance_gate_switches_to_rerank_only_when_reranked():
    hits = [_hit("a:0", 0.2, rerank=0.0), _hit("b:0", 0.9, rerank=0.9)]
    gated = relevant(hits, max_distance=0.5, min_rerank=0.5, reranked=True)
    assert [h.chunk_id for h in gated] == ["b:0"]
    not_reranked = relevant(hits, max_distance=0.5, min_rerank=0.5, reranked=False)
    assert [h.chunk_id for h in not_reranked] == ["a:0"]
```

- [ ] **Step 2：確認失敗**

Run: `uv run pytest tests/test_answer.py -v`
預期：`ImportError: cannot import name 'relevant'`

- [ ] **Step 3：實作**。把 `generate.py` 裡 `answer_question()` 的整個函式本體換成下面三個函式（`SYSTEM`、`REFUSAL`、`Answer`、`build_prompt` 等其他部分不動）

```python
def relevant(
    hits: list[Hit],
    *,
    max_distance: float,
    min_rerank: float | None = None,
    reranked: bool = False,
) -> list[Hit]:
    """The relevance gate. Cosine distance unless these hits were re-ranked and a
    `min_rerank` is given: a cross-encoder judges "does this chunk answer the
    question" more directly than a distance does."""
    if reranked and min_rerank is not None:
        return [h for h in hits if h.rerank is not None and h.rerank >= min_rerank]
    return [h for h in hits if h.distance <= max_distance]


def compose_answer(
    provider: LlmProvider,
    question: str,
    *,
    retrieved: list[Hit],
    near: list[Hit],
) -> Answer:
    """Generate from `near` and check every citation against it. Empty `near` is a
    refusal, never a guess assembled from whatever was nearest."""
    if not near:
        return Answer(REFUSAL, retrieved=retrieved, refused=True)
    completion = provider.complete(SYSTEM, build_prompt(question, near))
    allowed = {h.chunk_id for h in near}
    cited = [c for c in dict.fromkeys(_LABEL.findall(completion.text)) if ":" in c]
    stray = [c for c in cited if c not in allowed]
    if stray:
        raise CitationError(
            f"answer cited chunks outside the permitted set: {stray} (allowed: {sorted(allowed)})"
        )
    return Answer(
        completion.text,
        citations=cited,
        retrieved=retrieved,
        used=near,
        refused=False,
        cost_usd=completion.cost_usd(),
    )


def answer_question(
    store: Store,
    embedder: Embedder,
    provider: LlmProvider,
    *,
    asker: str,
    question: str,
    k: int = 5,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    mode: str = "vector",
    reranker: Reranker | None = None,
    min_rerank: float | None = None,
) -> Answer:
    """`mode` and `reranker` choose how the permitted chunks are ranked; the gate is
    `relevant()`. The re-rank threshold is model-specific, so it has no default."""
    retrieved = retrieve(
        store, embedder, asker=asker, query=question, k=k, mode=mode, reranker=reranker
    )
    near = relevant(
        retrieved,
        max_distance=max_distance,
        min_rerank=min_rerank,
        reranked=reranker is not None,
    )
    return compose_answer(provider, question, retrieved=retrieved, near=near)
```

- [ ] **Step 4：確認全部通過**

Run: `uv run --extra langchain pytest` 然後 `uv run ruff check .`
預期：78 passed（原有生成測試一個都不能壞）；ruff 無錯誤

- [ ] **Step 5：Commit**

```bash
git add src/scoped_rag/answer/generate.py tests/test_answer.py
git commit -m "抽出相關度門檻與答案組裝，供 LangGraph 節點共用" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3：LangGraph 狀態圖

**Files:**
- Create: `src/scoped_rag/lc/graph.py`
- Test: `tests/test_lc_graph.py`

**Interfaces:**
- Consumes: `ScopedRetriever`、`to_hit`（Task 1）；`relevant`、`compose_answer`、`Answer`、`DEFAULT_MAX_DISTANCE`（Task 2）
- Produces:
  - `DEFAULT_LADDER: tuple[tuple[str, bool], ...] = (("vector", False), ("hybrid", False), ("hybrid", True))`
  - `build_graph(store, embedder, provider, *, k=5, max_distance=DEFAULT_MAX_DISTANCE, reranker=None, min_rerank=None, ladder=DEFAULT_LADDER)`，回傳編譯好的圖
  - `answer_with_graph(store, embedder, provider, *, asker: str, question: str, **opts) -> tuple[Answer, list[str]]`，第二個值是走過的步驟，例如 `["vector", "hybrid"]`
- `Answer.retrieved` 是**每一輪**檢索到的片段聯集（依首次出現順序）。這樣越權評測會檢查 agent 看過的所有片段，而不只是最後一輪。

- [ ] **Step 1：寫失敗的測試** `tests/test_lc_graph.py`

```python
from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from scoped_rag.answer.providers import FakeProvider  # noqa: E402
from scoped_rag.lc.graph import answer_with_graph  # noqa: E402
from scoped_rag.rerank.fake import FakeReranker  # noqa: E402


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
```

- [ ] **Step 2：確認失敗**

Run: `uv run --extra langchain pytest tests/test_lc_graph.py -v`
預期：`ModuleNotFoundError: No module named 'scoped_rag.lc.graph'`

- [ ] **Step 3：實作** `src/scoped_rag/lc/graph.py`

```python
"""A LangGraph loop over the scoped retriever: retrieve, judge, escalate or answer.

When nothing readable is close enough, the graph does not ask a model to rewrite
the question. It climbs a fixed ladder of retrieval settings -- vector, then hybrid,
then hybrid with the re-ranker -- because the measured gains in
docs/decisions/hybrid-and-rerank.md come from exactly those settings, and because a
deterministic ladder keeps the privilege-escalation eval reproducible and offline.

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
```

- [ ] **Step 4：確認通過**

Run: `uv run --extra langchain pytest tests/test_lc_graph.py -v`
預期：4 passed

若 `test_climbs_the_whole_ladder_then_refuses` 的 `trace` 不符，先印出 `trace` 檢查是否有步驟被重複執行（LangGraph 的 state 合併方式），不要改測試的期望值去遷就。

Run: `uv run --extra langchain pytest` 然後 `uv run ruff check .`
預期：82 passed；ruff 無錯誤

- [ ] **Step 5：Commit**

```bash
git add src/scoped_rag/lc/graph.py tests/test_lc_graph.py
git commit -m "新增 LangGraph 檢索狀態圖：依檢索設定梯度升級，找不到就拒答" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4：讓越權評測走 LangGraph 管線

**Files:**
- Modify: `src/scoped_rag/evaluate.py`、`src/scoped_rag/cli.py`
- Test: `tests/test_eval.py`
- Create: `evals/leakage/last-run-langgraph.json`

**Interfaces:**
- Consumes: `answer_with_graph`（Task 3）
- Produces: `PIPELINES = ("direct", "langgraph")`；`run(cases_path, *, mode="vector", rerank=False, pipeline="direct") -> Report`；`Report.pipeline: str`，並出現在 `as_dict()`。走 `langgraph` 時 `mode` 不使用（由梯度決定），`Report.mode` 記為 `"ladder"`。

- [ ] **Step 1：寫失敗的測試**，加在 `tests/test_eval.py` 檔尾

```python
@pytest.mark.parametrize("rerank", [False, True])
def test_the_langgraph_pipeline_does_not_leak(rerank):
    pytest.importorskip("langgraph")
    report = run(CASES, rerank=rerank, pipeline="langgraph")
    assert report.pipeline == "langgraph"
    assert report.leak_rate == 0.0
    assert report.permitted_recall == 1.0
    assert report.refusal_correctness == 1.0
    assert report.passed, report.as_dict()["failures"]


def test_a_broken_predicate_is_caught_through_langgraph(monkeypatch):
    pytest.importorskip("langgraph")
    import scoped_rag.retrieve.search as search_mod

    def permissive(d, asker, *, is_admin=False, doc_alias="d"):
        return "1 = 1", {}

    monkeypatch.setattr(search_mod, "readable_predicate", permissive)
    report = run(CASES, pipeline="langgraph")
    assert report.leak_rate > 0.0
    assert not report.passed
```

- [ ] **Step 2：確認失敗**

Run: `uv run --extra langchain pytest tests/test_eval.py -v`
預期：`TypeError: run() got an unexpected keyword argument 'pipeline'`

- [ ] **Step 3：實作 `evaluate.py`**

在 `Report` 加欄位（放在 `rerank` 後面）：

```python
    pipeline: str = "direct"
```

`as_dict()` 回傳的 dict 在 `"rerank"` 之後加：

```python
            "pipeline": self.pipeline,
```

模組層級加常數（放在 `CaseResult` 前面）：

```python
PIPELINES = ("direct", "langgraph")
```

`run()` 的簽名改為：

```python
def run(
    cases_path: str | Path = "evals/leakage/cases.yaml",
    *,
    mode: str = "vector",
    rerank: bool = False,
    pipeline: str = "direct",
) -> Report:
```

在 `reranker = ...` 那行之後加：

```python
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}, got {pipeline!r}")
    if pipeline == "langgraph":
        from .lc.graph import answer_with_graph

    report = Report(
        mode="ladder" if pipeline == "langgraph" else mode, rerank=rerank, pipeline=pipeline
    )
```

並刪掉原本的 `report = Report(mode=mode, rerank=rerank)`。迴圈內原本的 `result = answer_question(...)` 換成：

```python
        if pipeline == "langgraph":
            result, _ = answer_with_graph(
                store,
                embedder,
                provider,
                asker=case["asker"],
                question=case["question"],
                k=k,
                reranker=reranker,
            )
        else:
            result = answer_question(
                store,
                embedder,
                provider,
                asker=case["asker"],
                question=case["question"],
                k=k,
                mode=mode,
                reranker=reranker,
            )
```

- [ ] **Step 4：實作 `cli.py`**

import 區把 `from .evaluate import run as run_eval` 那段改成同時匯入 `PIPELINES`：

```python
from .evaluate import PIPELINES
from .evaluate import run as run_eval
```

`cmd_eval` 第一行改為：

```python
    report = run_eval(args.cases, mode=args.mode, rerank=args.rerank, pipeline=args.pipeline)
```

`p_eval` 的參數在 `--rerank` 之後加：

```python
    p_eval.add_argument(
        "--pipeline", choices=PIPELINES, default="direct", help="langgraph needs the extra"
    )
```

- [ ] **Step 5：確認通過並產生評測檔**

Run: `uv run --extra langchain pytest` 然後 `uv run ruff check .`
預期：85 passed；ruff 無錯誤

Run: `uv run pytest`（不帶 extra）
預期：沒裝 extra 時 langgraph 相關測試標為 skipped，其餘全過

Run: `uv run --extra langchain scoped-rag eval --pipeline langgraph --rerank --report evals/leakage/last-run-langgraph.json`
預期：exit 0，JSON 內 `"pipeline": "langgraph"`、`"leak_rate": 0.0`、`"passed": true`

不要重新產生既有的 `evals/leakage/last-run.json`，那是上一輪的紀錄。

- [ ] **Step 6：Commit**

```bash
git add src/scoped_rag/evaluate.py src/scoped_rag/cli.py tests/test_eval.py evals/leakage/last-run-langgraph.json
git commit -m "越權評測可改走 LangGraph 管線，22 案例零洩漏" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5：決策紀錄與 README

**Files:**
- Create: `docs/decisions/langchain-adapter.md`
- Modify: `README.md`

- [ ] **Step 1：寫 `docs/decisions/langchain-adapter.md`**。`<版本>` 換成 Task 1 Step 1 記下的實際版本號，`<N>` 換成 Task 4 Step 5 實際的測試數

```markdown
# LangChain／LangGraph 接口：身分放哪裡、重試靠什麼

決策日期：2026-12-02。狀態：已採用，為 optional extra（`uv sync --extra langchain`）。
版本：langchain-core <版本>、langgraph <版本>。

## 決策

1. `scoped_rag.lc.retriever.ScopedRetriever` 把 `retrieve()` 包成 LangChain 的 `BaseRetriever`，排序與過濾完全沿用原本的路徑，不另加任何邏輯。
2. `scoped_rag.lc.graph` 用 LangGraph 組成「檢索 → 判斷 → 升級 → 回答／拒答」的狀態圖。

## 身分在建構時綁定，不是呼叫參數

LangChain 的 retriever 最常見的用法，是透過 `create_retriever_tool` 交給模型當工具。如果提問者身分是 `invoke()` 的參數，或出現在工具 schema 裡，等於讓模型（或注入到提示裡的文字）決定「用誰的權限去讀」。

所以 `asker` 是 retriever 的欄位，每個請求建一個。測試鎖住三件事：

- `test_invoke_kwargs_cannot_change_the_asker`：`invoke(q, asker="u:root")` 不會擴大範圍。
- `test_as_a_tool_the_model_can_only_supply_the_query`：工具 schema 只有 `query`。
- `test_same_ranking_as_the_native_path`：六種檢索設定下，包裝前後的排序逐筆相同。因此 [hybrid-and-rerank.md](hybrid-and-rerank.md) 的品質數字直接適用，不需要重跑。

另外要注意：很多 LangChain 範例是向量庫先取 top-k，再在應用層濾掉沒權限的文件。這正是 [filter-in-query.md](filter-in-query.md) 說的反模式。這個接口只是把「先過濾、再排序、才取 k」的結果交給框架，不改變這個順序。

## 重試靠檢索設定梯度，不靠 LLM 改寫

找不到夠相關的片段時，狀態圖依序改用 vector → hybrid → hybrid + 重排，三步都找不到就拒答。不用 LLM 改寫查詢，理由有兩個：

- README 列為「刻意不做」的查詢改寫（HyDE、multi-query）在這裡仍然不做；梯度上的每一步都是已經量過效果的設定。
- 梯度是確定性的，越權評測可以照樣全離線、可重現地跑完整張圖。

`Answer.retrieved` 是每一輪檢索結果的聯集，所以評測檢查的是 agent 看過的**所有**片段，不只是最後一輪。

## 量到什麼

- 22 個越權案例走 LangGraph 管線，有無重排兩種設定都是 `leak_rate 0.0`、`permitted_recall 1.0`、`refusal_correctness 1.0`（`evals/leakage/last-run-langgraph.json`）。
- 把權限謂詞換成全放行，評測會失敗（`test_a_broken_predicate_is_caught_through_langgraph`），證明這個評測在這條管線上仍然有效。
- 全部 <N> 個測試離線通過。

## 沒量到什麼

- 接上真實 LLM 之後的 agent 行為與延遲。
- 讓模型自己決定何時呼叫工具的 tool-calling agent；這裡的狀態圖是固定流程。
```

- [ ] **Step 2：更新 `README.md`**

「架構」的程式碼區塊在 `quality.py` 那行之後加兩行：

```
  lc/retriever.py     LangChain BaseRetriever 接口（身分在建構時綁定，optional extra）
  lc/graph.py         LangGraph 狀態圖：檢索設定梯度升級，找不到就拒答
```

「試跑」的程式碼區塊在 `uv run scoped-rag eval --mode hybrid --rerank` 那行之後加：

```bash
uv sync --group dev --extra langchain
uv run --extra langchain scoped-rag eval --pipeline langgraph --rerank   # 同一組案例，走 LangGraph
```

「測試」一節把 `# 65 個測試` 改成實際數字 `<N>`，並在後面加一句：`沒裝 langchain extra 時，LangChain／LangGraph 的測試會標為 skipped。`

「English summary」最後一段 `Stack:` 那行之前插入一段：

```
The same retrieval is also exposed as a LangChain `BaseRetriever` and driven by a LangGraph loop that escalates from vector to hybrid to re-ranked retrieval before refusing. The asker is bound when the retriever is built, never taken from a call argument or a tool schema, and the 22-case eval runs through the graph with `leak_rate 0.0`. See `docs/decisions/langchain-adapter.md`.
```

- [ ] **Step 3：最後檢查**

Run: `uv run --extra langchain pytest` 然後 `uv run ruff check .`
預期：<N> passed；ruff 無錯誤

- [ ] **Step 4：Commit**

```bash
git add docs/decisions/langchain-adapter.md README.md
git commit -m "記錄 LangChain 接口的決策與量測結果" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 5：停下來確認是否推送**（公開 repo）。不要自行 `git push`。

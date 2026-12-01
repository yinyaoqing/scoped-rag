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

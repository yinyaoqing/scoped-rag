# LangChain／LangGraph 接口：身分放哪裡、重試靠什麼

決策日期：2026-12-02。狀態：已採用，為 optional extra（`uv sync --extra langchain`）。
版本：langchain-core 1.8.5、langgraph 1.2.25。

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

資料庫沒有關鍵字索引時，hybrid 那一步會拋 `TermIndexMissing`，不會悄悄拒答，符合本 repo「寧可明確失敗、不默默退回」的原則。

`Answer.retrieved` 是每一輪檢索結果的聯集，所以評測檢查的是 agent 看過的**所有**片段，不只是最後一輪。

## 量到什麼

- 22 個越權案例走 LangGraph 管線，有無重排兩種設定都是 `leak_rate 0.0`、`permitted_recall 1.0`、`refusal_correctness 1.0`（`tests/test_eval.py::test_the_langgraph_pipeline_does_not_leak` 兩種設定都跑；`evals/leakage/last-run-langgraph.json` 記錄的是重排開啟那一次）。
- 把權限謂詞換成全放行，評測會失敗（`test_a_broken_predicate_is_caught_through_langgraph`），顯示這個評測在這條管線上仍然抓得到洩漏（在 vector 那一步就抓到）。
- 每一步檢索到的片段都被檢查：`tests/test_lc_graph.py::test_retrieved_is_the_union_of_every_step` 鎖住 `Answer.retrieved` 是各步結果的聯集、沒有重複。
- 全部 87 個測試離線通過（沒裝 extra 時 67 個通過、5 個 skipped）。

## 沒量到什麼

- 接上真實 LLM 之後的 agent 行為與延遲。
- 讓模型自己決定何時呼叫工具的 tool-calling agent；這裡的狀態圖是固定流程。

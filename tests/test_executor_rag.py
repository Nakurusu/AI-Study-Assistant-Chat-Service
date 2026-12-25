"""Executor RAG path with a scripted model (no network): preselect by retrieval rank and
query_material dedup across preselect + tool calls, as the real turn loop runs them."""
from __future__ import annotations

import asyncio
import json

from agent.channel import DeltaChannel
from agent.config import Settings
from agent.embedder import FakeEmbedder
from agent.executor import ExecutorDeps, run_turn
from agent.indexer import build_index
from agent.model_client import Delta, ToolCall, Usage
from agent.retriever import Retriever
from agent.storage import Repo
from agent.strategies import default_registry
from agent.tools import default_tool_registry

OWNER = "inst-test"


class ScriptedModel:
    """ModelClient seam stand-in: each call emits the next scripted round of tool calls."""

    def __init__(self, script: list[list[dict]]):
        self.script = script
        self.calls: list[list[dict]] = []

    async def stream_chat(self, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        for i, call in enumerate(self.script.pop(0) if self.script else []):
            yield ToolCall(id=f"call_{len(self.calls)}_{i}", name=call["name"], arguments=call["arguments"])
        yield Delta(content="好的。")
        yield Usage(input_tokens=1, output_tokens=1)


def _run_turn(repo: Repo, db_path, script: list[list[dict]], user_message: str, *, indexed: bool = True):
    retriever = None
    if indexed:
        asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))
        retriever = Retriever(repo, FakeEmbedder(dim=8))
    settings = Settings(db_path=db_path)
    model = ScriptedModel(script)
    deps = ExecutorDeps(repo, settings, default_registry(), default_tool_registry(), model,
                        DeltaChannel(), OWNER, retriever=retriever)
    turn = repo.try_claim("c-demo", user_message, OWNER, "explain-first", 1)["turn"]
    asyncio.run(run_turn(deps, turn))
    return repo.get_turn(turn["id"]), model


def test_executor_preselects_by_rank_and_dedups_tool_results(repo, db_path):
    query = "判别式 实数根"
    turn, model = _run_turn(
        repo, db_path,
        [[{"name": "query_material", "arguments": {"query": query}}],
         [{"name": "query_material", "arguments": {"query": query}}]],
        "我想学习判别式")
    assert turn["status"] == "completed" and turn["context_builder_version"] == "cb-v2"
    by_title = {json.loads(c["meta"])["title"]: c for c in repo.list_topic_chunks("t-quadratic", "preset-v1")}
    disc = by_title["判别式"]["id"]

    # preselect is retrieval-ranked (keyword hit first) and fills the cap, not keyword-gated
    plan = json.loads(turn["plan_doc"])
    assert plan["context"]["window_params"]["material_ranking"] == "retrieval"
    assert plan["context"]["snippet_ids"][0] == disc and len(plan["context"]["snippet_ids"]) == 3

    # three model calls, two query_material calls with the same query
    assert len(model.calls) == 3
    assert [t["tool_name"] for t in repo.get_tool_calls(turn["id"])] == ["query_material"] * 2
    first, second = (json.loads(m["content"]) for m in model.calls[-1] if m["role"] == "tool")
    assert "判别式" in [s["title"] for s in first["already_in_context"]]
    assert disc not in [s["id"] for s in first["snippets"]]
    assert second["snippets"] == [] and second["note"] == "相关片段已在上下文中"
    assert len(second["already_in_context"]) == 3

    # no chunk text reaches the model twice: system prompt + every tool result of the last call
    for chunk in by_title.values():
        copies = sum(chunk["text"][:24] in (m["content"] or "") for m in model.calls[-1])
        assert copies <= 1, chunk["text"][:12]

    # audit: preselected + delivered refs; the preselected chunk is never a tool ref
    rows = {(r["source"], r["snippet_id"]) for r in repo.get_turn_context(turn["id"])}
    assert ("preselected", disc) in rows and ("tool", disc) not in rows
    assert {sid for source, sid in rows if source == "tool"} == {s["id"] for s in first["snippets"]}


def test_executor_without_index_keeps_keyword_preselect(db_path):
    """No ready index => degraded candidates carry no score => keyword rule (unchanged path)."""
    repo = Repo(db_path)
    try:
        turn, model = _run_turn(repo, db_path, [], "韦达定理是什么", indexed=False)
        assert turn["status"] == "completed"
        assert json.loads(turn["plan_doc"])["context"]["window_params"]["material_ranking"] == "keyword"
        system = model.calls[0][0]["content"]
        assert "《韦达定理》：" in system and "【预选材料】" in system
    finally:
        repo.close()

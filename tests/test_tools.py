"""Tool layer: material query (retriever + keyword degrade), behavior tools, preset-key judging."""
from __future__ import annotations

import asyncio
import json

from agent.embedder import FakeEmbedder
from agent.indexer import build_index
from agent.retriever import Retriever
from agent.tools import ToolContext, default_tool_registry, normalize_answer


def _ctx(repo, retriever=None, version=None):
    return ToolContext(repo=repo, conversation=repo.get_conversation("c-demo"),
                       turn_id="turn-x", owner="inst-A", fence=0,
                       retriever=retriever, index_version=version)


def test_registry_and_schemas():
    reg = default_tool_registry()
    assert reg.names() == ["ask_question", "judge_answer", "provide_explanation", "query_material"]
    schemas = reg.schemas(["query_material", "ask_question"])
    assert [s["function"]["name"] for s in schemas] == ["query_material", "ask_question"]
    assert schemas[0]["type"] == "function"
    assert "query" in schemas[0]["function"]["parameters"]["properties"]
    assert reg.schemas(["ghost"]) == []


def test_query_material_keyword_degrade(repo):
    tool = default_tool_registry().get("query_material")
    res = asyncio.run(tool.execute({"query": "韦达定理"}, _ctx(repo)))
    payload = json.loads(res.content)
    assert len(payload["snippets"]) == 1
    assert payload["snippets"][0]["title"] == "韦达定理"
    assert res.snippet_refs == [payload["snippets"][0]["id"]]

    many = asyncio.run(tool.execute({"query": "判别式 求根 韦达 因式分解 配方 常见错误 一般式"}, _ctx(repo)))
    assert len(json.loads(many.content)["snippets"]) == 3

    empty = asyncio.run(tool.execute({"query": "毫不相关的查询"}, _ctx(repo)))
    assert json.loads(empty.content)["snippets"] == []
    assert "note" in json.loads(empty.content)


def test_query_material_via_retriever(repo):
    asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))
    r = Retriever(repo, FakeEmbedder(dim=8))
    tool = default_tool_registry().get("query_material")
    res = asyncio.run(tool.execute({"query": "韦达定理 两根之和"}, _ctx(repo, retriever=r, version=1)))
    payload = json.loads(res.content)
    assert payload["snippets"]
    entries = set(repo.get_index_entries("t-quadratic", 1))
    assert all(s["id"] in entries for s in payload["snippets"])
    assert res.snippet_refs == [s["id"] for s in payload["snippets"]]


def _turn_with_preselect(repo, titles: list[str], retriever=None, version=None) -> ToolContext:
    """A running turn whose plan preselected the given preset materials (turn_context rows)."""
    by_title = {json.loads(c["meta"])["title"]: c["id"]
                for c in repo.list_topic_chunks("t-quadratic", "preset-v1")}
    turn = repo.try_claim("c-demo", "提问", "inst-A", "explain-first", 1)["turn"]
    assert repo.write_plan(turn["id"], "inst-A", 0, actual_strategy="explain-first", actual_version=1,
                           fallback_reason=None, plan_doc={}, plan_schema_version=1,
                           context_builder_version="cb-v2",
                           preselected_snippets=[by_title[t] for t in titles])
    return ToolContext(repo=repo, conversation=repo.get_conversation("c-demo"), turn_id=turn["id"],
                       owner="inst-A", fence=0, retriever=retriever, index_version=version)


def test_query_material_dedups_snippets_already_in_context(repo):
    asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))
    r = Retriever(repo, FakeEmbedder(dim=8), top_k=3)
    tool = default_tool_registry().get("query_material")
    ctx = _turn_with_preselect(repo, ["判别式"], retriever=r, version=1)

    res = asyncio.run(tool.execute({"query": "判别式 实数根"}, ctx))
    payload = json.loads(res.content)
    returned = [s["id"] for s in payload["snippets"]]
    preselected = repo.get_turn_context(ctx.turn_id)[0]["snippet_id"]
    hits = asyncio.run(r.retrieve("t-quadratic", "判别式 实数根", top_k=3))
    assert hits[0].chunk_id == preselected  # the best match is the one already in the prompt
    assert preselected not in returned  # ...so its text is not sent twice
    assert [s["id"] for s in payload["already_in_context"]] == [preselected]
    assert all("content" not in s for s in payload["already_in_context"])
    assert res.snippet_refs == returned
    assert returned == [h.chunk_id for h in hits if h.chunk_id != preselected]  # retriever rank order

    # the executor records delivered refs as tool rows: a second call must not repeat them either
    assert repo.add_context_snippets(ctx.turn_id, "inst-A", 0, res.snippet_refs)
    again = json.loads(asyncio.run(tool.execute({"query": "判别式 实数根"}, ctx)).content)
    assert again["snippets"] == [] and again["note"] == "相关片段已在上下文中"
    assert len(again["already_in_context"]) == len(hits)
    rows = {(row["source"], row["snippet_id"]) for row in repo.get_turn_context(ctx.turn_id)}
    assert ("tool", preselected) not in rows  # preselected chunk is never recorded as tool-fetched
    assert {sid for source, sid in rows if source == "tool"} == set(res.snippet_refs)


def test_query_material_keyword_degrade_dedups_too(repo):
    tool = default_tool_registry().get("query_material")
    ctx = _turn_with_preselect(repo, ["韦达定理"])
    res = asyncio.run(tool.execute({"query": "韦达定理 两根之和"}, ctx))
    payload = json.loads(res.content)
    assert payload["snippets"] == [] and res.snippet_refs == []
    assert payload["note"] == "相关片段已在上下文中"
    assert [s["title"] for s in payload["already_in_context"]] == ["韦达定理"]


def test_ask_question_valid_and_invalid(repo):
    tool = default_tool_registry().get("ask_question")
    ok = asyncio.run(tool.execute({"question_id": "q-disc-01", "question_text": "Δ 是多少？"}, _ctx(repo)))
    payload = json.loads(ok.content)
    assert payload["status"] == "recorded" and payload["question_id"] == "q-disc-01"
    bad = asyncio.run(tool.execute({"question_id": "q-ghost", "question_text": "?"}, _ctx(repo)))
    payload = json.loads(bad.content)
    assert payload["error"] == "unknown question_id"
    assert "q-disc-01" in payload["available"]


def test_provide_explanation(repo):
    tool = default_tool_registry().get("provide_explanation")
    res = asyncio.run(tool.execute({"knowledge_point": "判别式"}, _ctx(repo)))
    assert json.loads(res.content) == {"status": "recorded", "knowledge_point": "判别式"}
    assert res.result_ref == {"knowledge_point": "判别式"}


def test_judge_answer_correct_wrong_and_normalization(repo):
    tool = default_tool_registry().get("judge_answer")
    ctx = _ctx(repo)
    for answer in ("1", "Δ=1", " １ ", "Δ = 1", "判别式为1"):
        res = asyncio.run(tool.execute({"question_id": "q-disc-01", "user_answer": answer}, ctx))
        assert json.loads(res.content)["correct"] is True, answer
    wrong = asyncio.run(tool.execute({"question_id": "q-disc-01", "user_answer": "49"}, ctx))
    payload = json.loads(wrong.content)
    assert payload["correct"] is False
    assert payload["expected"] == "1"
    assert payload["knowledge_point"] == "判别式"
    assert wrong.answer_event["correct"] is False
    assert wrong.answer_event["question_id"] == "q-disc-01"
    assert wrong.answer_event["user_id"] == "u-demo"
    bad = asyncio.run(tool.execute({"question_id": "q-ghost", "user_answer": "1"}, ctx))
    assert json.loads(bad.content)["error"] == "unknown question_id"
    assert bad.answer_event is None


def test_normalize_answer():
    assert normalize_answer("  Δ = 1 ") == "δ=1"
    assert normalize_answer("（a≠0）。") == "(a≠0)"
    assert normalize_answer("x²") == "x2"

"""Narrated end-to-end demo for presentation.

Self-managed temp DB + dedicated uvicorn subprocess (never touches your data).
Opens with a RAG retrieval scene, then runs a scripted conversation showing:
strategy probe gate, wrong-answer judge+explain tool loop, history/audit
two-block read, explicit cancel, disconnect-background-continue, and strategy
switch. Real model API.

Usage: python scripts/demo.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import httpx

from agent.storage import Repo, load_seed
from tests.server import LONG_PROMPT, Server, create_conversation, run_stream, sse_events, wait_turn


def say(title: str) -> None:
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")


def brief(text: str, n: int = 160) -> str:
    text = text.replace("\n", " ")
    return text[:n] + ("…" if len(text) > n else "")


def audit(base: str, cid: str, tid: str) -> dict:
    return httpx.get(f"{base}/conversations/{cid}/turns/{tid}", timeout=10).json()


def trace(a: dict) -> str:
    items = sorted(
        [(c["call_seq"], "model", c["model_id"]) for c in a["model_calls"]]
        + [(c["call_seq"], "tool", c["tool_name"]) for c in a["tool_calls"]],
    )
    return " → ".join(f"{k}:{n}" for _, k, n in items)


def _read_only(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def wait_index(db: Path, timeout: float = 60.0) -> dict | None:
    """The service builds the topic index in the background (a real embedding call);
    the first turn must not race it or it degrades to keyword-only retrieval."""
    deadline = time.monotonic() + timeout
    while True:
        con = _read_only(db)
        try:
            row = con.execute(
                "SELECT topic_id, index_version FROM index_meta WHERE status='ready' "
                "ORDER BY index_version DESC LIMIT 1").fetchone()
            if row:
                n = con.execute("SELECT COUNT(*) FROM index_entries WHERE topic_id=? AND index_version=?",
                                (row["topic_id"], row["index_version"])).fetchone()[0]
                return {"version": row["index_version"], "chunks": n}
        finally:
            con.close()
        if time.monotonic() > deadline:
            return None
        time.sleep(0.2)


def retrieval_facts(db: Path, a: dict) -> dict:
    """What retrieval did for one turn, straight from the audit tables: the plan's
    preselected chunk ids (rank order), retrieval_events, and chunk titles."""
    pre_ids = ((a.get("plan_doc") or {}).get("context") or {}).get("snippet_ids", [])
    con = _read_only(db)
    try:
        titles = {r["id"]: json.loads(r["meta"]).get("title", "")
                  for r in con.execute("SELECT id, meta FROM chunks")}
        events = [dict(r) for r in con.execute(
            "SELECT source, degraded, index_version, top_k FROM retrieval_events "
            "WHERE turn_id=? ORDER BY id", (a["turn"]["turn_id"],))]
    finally:
        con.close()
    return {"preselected": [titles.get(i, "?") for i in pre_ids], "titles": titles,
            "preselect": next((e for e in events if e["source"] == "preselect"), None),
            "tools": [e for e in events if e["source"] == "tool"]}


def main() -> None:
    db = Path(tempfile.mkdtemp()) / "demo.db"
    repo = Repo(db)
    load_seed(repo, ROOT / "seeds" / "seed.json", "agent-seed-v1")
    repo.close()
    server = Server(db).start()
    base = server.base_url
    print(f"服务已起：{base}（独立临时 DB，不碰你的数据）")

    try:
        say("幕0 RAG 检索：问法不含任何预置关键词 → 向量+关键词混合召回 → 按融合名次预选 3 条进上下文")
        idx = wait_index(db)
        print(f"索引：{'就绪 version=%d，%d 个切块（后台构建、原子发布）' % (idx['version'], idx['chunks']) if idx else '60s 内未就绪，将降级为关键词检索'}")
        rag_cid = create_conversation(base, "explain-first", 1)
        print("用户：x²−5x+6=0 怎么解？")
        evs0, tid0 = run_stream(base, rag_cid, "x²−5x+6=0 怎么解？", "demo-rag-1")
        a0 = audit(base, rag_cid, tid0)
        f0 = retrieval_facts(db, a0)
        print("预选材料（检索 top-k 候选 → 按融合名次取前 3，写入 system prompt）："
              + (" ".join(f"《{t}》" for t in f0["preselected"]) or "（无）"))
        if f0["preselect"]:
            e = f0["preselect"]
            print(f"检索审计 retrieval_events：source=preselect index_version={e['index_version']} "
                  f"degraded={e['degraded']} 候选={len(json.loads(e['top_k']))}")
        n = 0
        for t in a0["tool_calls"]:
            if t["tool_name"] != "query_material":
                continue
            ev = f0["tools"][n] if n < len(f0["tools"]) else None
            n += 1
            delivered = t["result_ref"] or []
            hits = [h["chunk_id"] for h in json.loads(ev["top_k"])] if ev else []
            new = " ".join(f"《{f0['titles'].get(i, '?')}》" for i in delivered)
            print(f"模型追加查询 query_material({t['args'].get('query')!r})：命中 {len(hits)} 条 → "
                  f"新下发 {len(delivered)} 条{new}；已在上下文 {len(hits) - len(delivered)} 条"
                  "（只回标题，不重复正文）")
        if n == 0:
            print("模型未追加查询（预选材料已够用）")
        print(f"助手：{brief(a0['messages'][1]['content'])}" if evs0[-1][0] == "done" else f"终止事件：{evs0[-1]}")

        say("幕1 建对话：practice-first（练习优先）")
        cid = create_conversation(base, "practice-first", 1)
        print(f"conversation_id = {cid}")

        say("幕2 首轮：练习优先应先出题探测（首轮工具门控不含 provide_explanation）")
        print("用户：我想复习一元二次方程")
        evs, tid = run_stream(base, cid, "我想复习一元二次方程", "demo-1")
        a = audit(base, cid, tid)
        print(f"SSE 终止事件：{evs[-1][0]}")
        print(f"执行轨迹：{trace(a)}")
        print(f"工具：{[t['tool_name'] for t in a['tool_calls']]}（应含 ask_question、不含 provide_explanation）")
        print(f"助手：{brief(a['messages'][1]['content'])}")

        say("幕3 答错：judge_answer 判错 → provide_explanation 讲解（行为工具闭环）")
        print("用户：判别式那道题，我觉得 Δ 是 49")
        evs2, tid2 = run_stream(base, cid, "判别式那道题，我觉得 Δ 是 49", "demo-2")
        a2 = audit(base, cid, tid2)
        print(f"执行轨迹：{trace(a2)}")
        for t in a2["tool_calls"]:
            print(f"  tool {t['tool_name']} args={t['args']} result={t['result_ref']}")
        print(f"助手：{brief(a2['messages'][1]['content'], 220)}")

        say("幕4 历史与审计：GET messages = messages + turns 两块")
        hist = httpx.get(f"{base}/conversations/{cid}/messages", timeout=10).json()
        for t in hist["turns"]:
            print(f"  turn{t['turn_seq']} {t['status']} actual={t['actual_strategy']} "
                  f"in={t['input_tokens']} out={t['output_tokens']} {t['latency_ms']}ms tools={t['tool_count']}")

        say("幕5 显式取消：流式中 cancel → interrupted(user_cancel)，partial 保留")
        print(f"用户：{brief(LONG_PROMPT, 50)}")
        evs3, tid3 = run_stream(
            base, cid, LONG_PROMPT, "demo-cancel",
            mid_delta=lambda t: httpx.post(f"{base}/conversations/{cid}/turns/{t}/cancel", timeout=10),
        )
        h3 = httpx.get(f"{base}/conversations/{cid}/messages", timeout=10).json()
        p3 = next(m for m in h3["messages"] if m["turn_id"] == tid3 and m["role"] == "assistant")
        print(f"终止事件：{evs3[-1][0]} reason={evs3[-1][1].get('reason')}；partial={p3['is_partial']}，已存 {len(p3['content'])} 字")

        say("幕6 断线后台继续：首 delta 后主动断开 → 轮次仍 completed、回复完整")
        print("用户：请讲解韦达定理。")
        tid4 = None
        with httpx.Client(timeout=180) as c:
            with c.stream("POST", f"{base}/conversations/{cid}/messages",
                          json={"content": "请讲解韦达定理。", "client_msg_id": "demo-disc"}) as r:
                for et, data in sse_events(r):
                    if et == "turn_started":
                        tid4 = data["turn_id"]
                    if et == "delta":
                        break  # 主动断连
        tb = wait_turn(base, cid, tid4)
        h4 = httpx.get(f"{base}/conversations/{cid}/messages", timeout=10).json()
        p4 = next(m for m in h4["messages"] if m["turn_id"] == tid4 and m["role"] == "assistant")
        print(f"断连后轮次状态：{tb['status']}；is_partial={p4['is_partial']}，完整回复 {len(p4['content'])} 字")
        print(f"助手（重读历史可见）：{brief(p4['content'])}")

        say("幕7 切换策略：PATCH explain-first → 下一轮先讲解后出题")
        httpx.patch(f"{base}/conversations/{cid}/strategy",
                    json={"strategy_name": "explain-first", "strategy_version": 1}, timeout=10)
        print("用户：判别式是什么？")
        evs5, tid5 = run_stream(base, cid, "判别式是什么？", "demo-switch")
        a5 = audit(base, cid, tid5)
        print(f"actual={a5['turn']['actual_strategy']}；轨迹：{trace(a5)}")
        print(f"助手：{brief(a5['messages'][1]['content'])}")
        print("（explain-first：若同轮既讲解又出题，provide_explanation 必先于 ask_question；本轮可能纯讲解）")

        say("小结：本 demo 验证的能力")
        print(" RAG 检索（混合召回 / 按融合名次预选 / 工具查询去重）/ 策略门控 / 行为工具闭环 / 审计两块")
        print(" / 取消 / 断线后台继续 / 策略切换 —— 全部真实 API")
        print(" 延伸材料：eval/evidence/tool_call_example.md（工具闭环证据）")
        print("           eval/REPORT.md（两策略两跑对比）")
        print("           docs/architecture.png（架构图）")
        print(f"           {base}/docs（OpenAPI 交互）")
    finally:
        server.stop()
        print("\n服务已停止，临时 DB 留存于", db)


if __name__ == "__main__":
    main()

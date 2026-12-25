"""#24 eval snapshot: both runs share ONE built index (same index_version, no re-embed)."""
from __future__ import annotations

import asyncio
import json
import shutil

from agent.embedder import FakeEmbedder
from agent.retriever import Retriever
from agent.storage import Repo
from eval.harness import build_snapshot, gold_titles, probe_retrieval
from tests.server import SEED_PATH

CASES = SEED_PATH.parent.parent / "eval" / "cases.json"


def test_snapshot_two_runs_same_index(tmp_path):
    snap = build_snapshot(SEED_PATH, CASES, tmp_path / "snap.db", FakeEmbedder(dim=8))
    versions = []
    for name in ("run1.db", "run2.db"):
        dst = tmp_path / name
        shutil.copyfile(snap, dst)
        repo = Repo(dst)
        idx = repo.get_ready_index("t-quadratic")
        versions.append((idx["index_version"], idx["chunker_version"], idx["embedder_version"]))
        repo.create_eval_run(name, repo.get_meta("seed_manifest_hash"), "m", {}, {}, "1",
                             idx["index_version"], idx["chunker_version"], idx["embedder_version"])
        row = repo.get_eval_run(name)
        assert row["index_version"] == idx["index_version"]
        repo.close()
    assert versions[0] == versions[1] == (1, "preset-v1", "emb-v1")
    # identical embeddings (no re-embed drift)
    r1, r2 = Repo(tmp_path / "run1.db"), Repo(tmp_path / "run2.db")
    cid = r1.get_index_entries("t-quadratic", 1)[0]
    assert r1.get_embedding(cid, "emb-v1") == r2.get_embedding(cid, "emb-v1")
    r1.close()
    r2.close()


def test_recall_probe_on_snapshot(tmp_path):
    snap = build_snapshot(SEED_PATH, CASES, tmp_path / "snap.db", FakeEmbedder(dim=8))
    repo = Repo(snap)
    gold = json.loads((SEED_PATH.parent.parent / "eval" / "checks.json").read_text())["retrieval_gold"]
    retr = Retriever(repo, FakeEmbedder(dim=8), top_k=5)

    async def probe(items):
        return await probe_retrieval(repo, retr, "t-quadratic", items, top_k=8, cap=3)

    # gold whose query carries the keyword: the keyword leg ranks the gold chunk first
    keyword_gold = [g for g in gold if "gold_title" in g]
    exact = asyncio.run(probe(keyword_gold))
    assert exact["recall_at_k"] == exact["mrr_at_k"] == exact["preselect_recall"] == 1.0
    assert exact["negatives"] == 0

    # the full set adds colloquial positives (vectors decide: random under FakeEmbedder)
    # and negatives (no gold: still return k hits, only their top cosine is reported)
    full = asyncio.run(probe(gold))
    assert full["positives"] + full["negatives"] == len(gold)
    assert full["negatives"] == sum(1 for g in gold if not gold_titles(g)) == 3
    assert 0.0 <= full["recall_at_k"] <= 1.0 and 0.0 <= full["mrr_at_k"] <= 1.0
    assert 0.0 <= full["preselect_recall"] <= 1.0
    assert -1.0 <= full["positive_top_cos_avg"] <= 1.0
    assert -1.0 <= full["negative_top_cos_avg"] <= 1.0
    assert (full["k"], full["top_k"], full["preselect_cap"]) == (5, 8, 3)
    repo.close()


def test_gold_titles_single_list_and_negative():
    assert gold_titles({"query": "q", "gold_title": "A"}) == ["A"]
    assert gold_titles({"query": "q", "gold_titles": ["A", "B"]}) == ["A", "B"]
    assert gold_titles({"query": "q", "gold_titles": []}) == []  # negative query
    assert gold_titles({"query": "q", "gold_title": None}) == []


def test_no_index_means_not_ready(tmp_path):
    repo = Repo(tmp_path / "empty.db")
    from agent.storage import load_seed
    load_seed(repo, SEED_PATH, "agent-seed-v1")
    assert repo.get_ready_index("t-quadratic") is None  # run_eval would refuse (force ready)
    repo.close()

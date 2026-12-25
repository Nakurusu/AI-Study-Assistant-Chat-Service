"""#21 Retriever: hybrid dot+keyword, tenant scoping, cross-worker version check, audit."""
from __future__ import annotations

import asyncio

from agent.embedder import FakeEmbedder
from agent.executor import candidates_from_hits
from agent.indexer import build_index
from agent.retriever import Retriever

FUSION_TOPIC = "t-fusion"


class _OneHotEmbedder:
    """Controlled vectors for fusion tests: each chunk text -> its own one-hot
    vector; any other text (the query) -> the given query vector."""

    def __init__(self, vectors: dict[str, list[float]], query_vector: list[float]):
        self.vectors, self.query_vector, self.model = vectors, query_vector, "onehot"
        self.dim = len(query_vector)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self.vectors.get(t, self.query_vector)) for t in texts]

    async def close(self) -> None:
        pass


def _fusion_fixture(repo, texts: list[str], metas: list[dict], chunk_ids: list[str]) -> dict:
    """Seed FUSION_TOPIC; the caller picks chunk ids and the query vector independently."""
    repo.con.execute("INSERT OR IGNORE INTO topics(id, title) VALUES(?, 'Fusion')", (FUSION_TOPIC,))
    doc = repo.create_document(FUSION_TOPIC, "D", "h-fusion")
    vectors: dict[str, list[float]] = {}
    for seq, (text, meta, cid) in enumerate(zip(texts, metas, chunk_ids)):
        repo.add_chunk(doc["id"], FUSION_TOPIC, seq, text, "preset-v1", f"h{seq}", meta=meta, chunk_id=cid)
        one_hot = [0.0] * len(texts)
        one_hot[seq] = 1.0
        vectors[text] = one_hot
    return vectors


def _built(repo):
    asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))
    return Retriever(repo, FakeEmbedder(dim=8), top_k=5)


def test_vector_self_match_and_scores_bounded(repo):
    r = _built(repo)
    chunks = repo.list_topic_chunks("t-quadratic", repo.get_ready_index("t-quadratic")["chunker_version"])
    target = chunks[2]
    hits = asyncio.run(r.retrieve("t-quadratic", target["text"]))
    self_hit = [h for h in hits if h.chunk_id == target["id"]]
    assert self_hit and abs(self_hit[0].vec_score - 1.0) < 1e-5
    assert all(-1.0 - 1e-6 <= h.vec_score <= 1.0 + 1e-6 for h in hits)
    assert len(hits) <= 5


def test_keyword_signal_contributes(repo):
    r = _built(repo)
    hits = asyncio.run(r.retrieve("t-quadratic", "韦达定理 两根之和"))
    assert any(h.kw_score > 0 for h in hits)


def test_top_k_limit(repo):
    r = _built(repo)
    hits = asyncio.run(r.retrieve("t-quadratic", "判别式", top_k=2))
    assert len(hits) <= 2


def test_fusion_without_keyword_hit_keeps_vector_order(repo):
    # chunk ids are the reverse of the vector order (uuid4 makes this random in production)
    texts = ["甲段落", "乙段落", "丙段落"]
    stub = _OneHotEmbedder(_fusion_fixture(repo, texts, [{}, {}, {}], ["b", "c", "a"]),
                           [1.0, 0.9, 0.8])  # 甲 best by cosine, 丙 worst
    asyncio.run(build_index(repo, stub, FUSION_TOPIC))
    hits = asyncio.run(Retriever(repo, stub, top_k=3).retrieve(FUSION_TOPIC, "没有任何关键词的问题"))
    assert [h.kw_score for h in hits] == [0, 0, 0]
    # zero keyword scores must not earn a keyword rank: pure vector order
    assert [h.chunk_id for h in hits] == ["b", "c", "a"]


def test_fusion_keyword_hit_ranks_first(repo):
    texts = ["甲段落", "乙段落", "丙段落"]
    metas = [{}, {}, {"title": "丙", "keywords": ["三角"]}]  # 丙 is worst by cosine
    stub = _OneHotEmbedder(_fusion_fixture(repo, texts, metas, ["a", "b", "c"]), [1.0, 0.9, 0.8])
    asyncio.run(build_index(repo, stub, FUSION_TOPIC))
    hits = asyncio.run(Retriever(repo, stub, top_k=3).retrieve(FUSION_TOPIC, "三角函数怎么学"))
    assert hits[0].chunk_id == "c" and hits[0].kw_score == 1
    assert [h.kw_score for h in hits[1:]] == [0, 0]


def test_identical_chunk_text_returned_once(repo):
    texts = ["重复正文", "重复正文", "其他正文"]
    vectors = _fusion_fixture(repo, texts, [{}, {}, {}], ["a", "b", "c"])
    stub = _OneHotEmbedder(vectors, [0.0, 1.0, 0.9])  # query closest to the duplicated text
    asyncio.run(build_index(repo, stub, FUSION_TOPIC))
    hits = asyncio.run(Retriever(repo, stub, top_k=3).retrieve(FUSION_TOPIC, "与正文有关的问题"))
    assert [h.kw_score for h in hits] == [0, 0]
    assert {repo.get_chunk(h.chunk_id)["text"] for h in hits} == {"重复正文", "其他正文"}
    assert len(hits) == 2  # k=3 but only two distinct texts


def test_candidates_from_hits_keep_rank_order_and_score(repo):
    r = _built(repo)
    hits = asyncio.run(r.retrieve("t-quadratic", "韦达定理 两根之和"))
    cands = candidates_from_hits(repo, hits)
    assert [c["id"] for c in cands] == [h.chunk_id for h in hits]
    assert [c["score"] for c in cands] == [h.score for h in hits]
    assert cands[0]["title"] == "韦达定理" and "content" in cands[0] and "keywords" in cands[0]


def test_tenant_scoping_and_no_index_degraded(repo):
    r = _built(repo)
    assert asyncio.run(r.retrieve("t-other", "判别式")) == []
    rows = repo.con.execute(
        "SELECT topic_id, degraded, index_version FROM retrieval_events WHERE topic_id='t-other'").fetchall()
    assert rows and rows[0]["degraded"] == 1 and rows[0]["index_version"] is None


def test_cross_worker_version_cache_invalidation(repo):
    r = _built(repo)
    asyncio.run(r.retrieve("t-quadratic", "判别式"))
    assert r.cache_version("t-quadratic") == 1
    asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))  # v2
    asyncio.run(r.retrieve("t-quadratic", "判别式"))
    assert r.cache_version("t-quadratic") == 2


def test_pinned_version_uses_old_entries(repo):
    r = _built(repo)
    v1_ids = set(repo.get_index_entries("t-quadratic", 1))
    asyncio.run(build_index(repo, FakeEmbedder(dim=8), "t-quadratic"))
    hits = asyncio.run(r.retrieve("t-quadratic", "判别式", pinned_version=1))
    assert hits and all(h.chunk_id in v1_ids for h in hits)
    ev = repo.con.execute(
        "SELECT index_version FROM retrieval_events ORDER BY id DESC LIMIT 1").fetchone()
    assert ev["index_version"] == 1


def test_retrieval_events_recorded(repo):
    r = _built(repo)
    asyncio.run(r.retrieve("t-quadratic", "韦达定理", turn_id="tX", conversation_id="cX", source="tool"))
    row = repo.con.execute(
        "SELECT turn_id, conversation_id, source, index_version, degraded, top_k FROM retrieval_events "
        "ORDER BY id DESC LIMIT 1").fetchone()
    assert row["turn_id"] == "tX" and row["source"] == "tool"
    assert row["index_version"] == 1 and row["degraded"] == 0
    import json as _j
    assert isinstance(_j.loads(row["top_k"]), list)

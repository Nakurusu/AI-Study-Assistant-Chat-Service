# RAG 设计定稿（D9，2026-12-01）

> 状态：已决策（七问 + P0 加减 + 评估快照修正）。**P0 已实现（#18–25，2026-12-02，全套 72 测试绿）**；P1 留 seam 未实现。
> 上游约束：D4 权威/派生+擦除优先、D5 策略纯、D6/B4 零改动扩展、D7 纯引用+tool-refs 入 turn_context、D8 审计=评估源、E2 同池、单机多进程 SQLite、高峰止血。

## 一、七问裁决

| # | 问题 | 裁决 | 理由 |
|---|---|---|---|
| 1 | 嵌入 API vs 本地 | **API**（OpenAI-compat 多语种），记录 model+dim | 本地吃 CPU 与高峰止血冲突；P0 不引入 |
| 2 | 向量存储 | **numpy 暴力 cosine**，sqlite-vec 留 seam | 预设 <1 万块，10k×1024 点积毫秒级；sqlite-vec 原生扩展会增加安装摩擦 |
| 3 | 上传/解析 | **P0 预置-only 走同一管线**；上传+PDF 放 P1 | P0 证明管线，不证明 500 页承诺 |
| 4 | 重排 | **P1** | top-k 后还有策略预选≤3，预设规模边际收益小 |
| 5 | 派生 purge | **必须 purge** | 向量可反演，tombstone 等于没删 |
| 6 | material_snippets | **迁到 documents/chunks 单一权威**；兼容视图仅测试需要时保留 | 双权威是腐化起点 |
| 7 | 降级 | **关键词兜底 + retrieval_degraded 标记**；但**评估跑强制 index ready，不允许降级** | 降级使两跑/两臂检索条件不同→E2 失效 |

## 二、P0 范围（加减后）

**加（工程三件：版本/隔离/可恢复 + 租户 + 审计）**
- `retrieval_events` 表：每次检索（preselect/tool）记 turn_id/topic(租户)/query/index_version/top_k(ids+scores)/source/degraded。
- **index_version 每查询校验**（多 worker）：检索前读 index_meta 确认 ready 版本；缓存若带版本须与 DB 当前 ready 版本一致否则失效重取（跨 worker 不偏斜）。
- **chunk 版本化**：chunks append-only per rebuild（chunk_version），历史 turn_context 引用可解析到当时版本；rebuild 不删旧 chunk，仅擦除 purge。
- **embed_status + 可续跑构建**：build 任务记 status(pending/embedding/ready/failed)+进度，中断可续跑（按 content_hash 幂等跳过已 embed 块）。
- **租户过滤**：检索一律按 conversation.topic_id  scoped（chunk/embedding 查询带 topic_id），retrieval_events 记 topic。
- **retrieval 审计**：retrieval_events + turn_context chunk refs，覆盖模型实际所见。

**减/推迟**
- sqlite-vec（numpy 够，留 seam）；PDF 解析/上传 API；rerank；混合检索里的 BM25（先**向量 + 现有子串/keyword_score**，分词器定了再上 BM25）。

## 三、评估修正（快照同索引）

- 两次跑**共用同一个已建好索引（同 index_version）**，不每次重 embed（向量微小漂移会使 recall 对比失真）。
- 最稳：**构建一次 → 快照 DB → 两跑都从快照起**。eval_runs 记 index_version/chunker_version/embedder_version；seed_manifest_hash 覆盖 preset docs/chunks。
- 评估强制 index ready（禁降级），保 E2 两臂/两跑检索条件一致。

## 四、数据模型（新增表）

- documents(id, topic_id, title, source_uri, content_hash, mime, page_count, status, created_at, deleted_at) — 权威。
- chunks(id, document_id, topic_id, ordinal, text, token_est, meta{page/section}, chunker_version, **chunk_version**, content_hash, created_at) — 派生、append-only per version。
- embeddings(chunk_id, embedder_version, model, dim, vector BLOB, created_at; PK(chunk_id,embedder_version)) — 派生。
- index_meta(topic_id, index_version, chunker_version, embedder_version, status, built_at; PK(topic_id,index_version)) — 保留历史版本。
- retrieval_events(id, turn_id, conversation_id, topic_id, query, index_version, top_k JSON, source, degraded, created_at) — 审计。
- turn_context 扩展存 chunk refs（preselected+tool）。

## 五、集成接缝（不破坏现有）

- 检索 IO 在 **executor**（Retriever），装 top-k 进 PlanInput.material_candidates；ContextBuilder/策略保持纯；检索只依赖 user_message+index → 两臂同池（E2）。
- plan.context / turn_context 存 **chunk_ids 纯引用**；删除解析为空。
- `search_material`/升级 query_material 工具做轮中反应式检索；allowed_tools 门控照旧。
- EmbedderClient / Retriever / Repo seam：P1 换 pgvector/外部向量库/本地嵌入只改注入。
- 构建后台 off-loop；单事务原子换版 index_version；在途轮次 plan 时钉住 index_version。

## 六、擦除

- 删 doc：tombstone + 毁 DEK(crypto-shred) + **purge 该 doc 全部 chunk_version 的 chunks/embeddings/index 条目** + bump index_version。
- 在途轮次 refs 解析为空；完成写校验 deleted_at 丢弃。删话题级联 + cancel running。

## 七、分阶段

- P0：上述加减后的最小可运行（预置走管线、numpy 向量、向量+子串混合、executor-candidates+工具、后台可续跑构建+原子换版、chunk 版本化、跨 worker 版本校验、租户过滤、retrieval 审计、erasure purge、评估快照同索引）。
- P1：上传+PDF 解析、rerank、BM25、sqlite-vec/pgvector/外部、索引队列/服务、指标、分页。

## 八、写表前定死细节（2026-12-02 用户补充）

1. **index_entries 成员表**：`index_entries(topic_id, index_version, chunk_id, PK(topic_id,index_version,chunk_id))`。index_meta 只答"版本/状态"，entries 答"v4 有哪些 chunk"。版本不可变：加/删文档=新版本+新 entries；旧版本保留到"无在途轮次 pin 它"再 GC。
2. **chunk 主键=UUID**（不用内容哈希，重切不悬空历史引用）；`UNIQUE(document_id, chunker_version, seq)` 承担同版不重复；旧 chunker_version 行保留供历史引用解析；索引只指当前版本。
3. **向量格式**：float32 little-endian BLOB；dim+model 写进 embeddings/index_meta；写入与查询均 L2 归一化→cosine 退化为点积（numpy 快一倍、迁 sqlite-vec 不改语义）；**维度不一致拒绝入库**（防暴力检索静默算错）。

## 九、任务/流程修正

- #23 拆为：purge 派生 + **触发重建**（bump index_version+生成不含被删块的新 entries），后者依赖 #20 构建入口。
- 每个任务"实现+本任务单测"再往下走；#25 只做回归集成。逐任务 commit，可独立回滚。
- **#18 严禁写 search/打分**：repo 只存取；排序/打分留 #21（防打分塞 SQL 后难拆）。

## 十、P0 任务清单（见任务系统）

schema/数据模型 → EmbedderClient+chunker → 可续跑构建+原子换版 → Retriever(向量+子串,租户,版本校验) → executor/工具集成+retrieval 审计 → 擦除 purge → 评估快照+检索检查 → 测试。

## 十一、实现状态（2026-12-02，P0 完成）

| 决策/任务 | 状态 | 落地文件 |
|---|---|---|
| D9.1 / #18 数据模型+单一权威 | ✅ | storage/schema.sql(documents/chunks/embeddings/index_meta/index_entries/retrieval_events)、repo.py、seed.py |
| D9.2 / #19 嵌入+chunker | ✅ | embedder.py(EmbedderClient/OpenAICompat/Fake)、chunker.py(chunk-v1) |
| D9.3 / #20 可续跑+原子换版 | ✅ | indexer.py(build_index/start_build_thread)、index_builds 表 |
| D9.4 / #21 检索+租户+版本校验 | ✅ | retriever.py(numpy 点积+keyword RRF、pin、缓存失效) |
| D9.4 / #22 executor/工具集成+降级 | ✅ | executor.py、tools.py(async+retriever)、api.py(lifespan)；legacy snippets 移除 |
| D9.5 / #23 擦除+传播 | ✅ | erasure.py(delete_document/delete_topic) |
| D9.6 / #24 评估快照+检索检查 | ✅ | eval/harness.py(build_snapshot/--snapshot/force-ready/recall)、checks.json、scripts/make_eval_snapshot.py |
| D9.7 / #25 测试+回归 | ✅ | tests/test_rag_*.py、test_eval_snapshot.py、test_eval_t5.py(快照)；72 绿 |

**P1 留 seam（未实现）**：上传+PDF/DOCX 解析（ingestion pipeline 口）、rerank（Retriever 融合后插槽）、BM25（关键词路，现子串）、sqlite-vec/pgvector/外部向量库（Retriever+Repo 注入）、索引队列/独立服务（indexer 口）、饱和指标/分页（API 口）。均只留接口/配置口，不预造实现。

## 十二、检索链路修正（2026-12-22）

审计 P0 检索链路后做的四项修正，均无新依赖；rerank 仍留 P1（语料 7 块属 tiny corpus，先建评估集）。

1. **RRF 只给命中块关键词名次**（retriever）：原实现对全部块排关键词名次，0 分块照样贡献 `1/(60+rank)`，并列按 chunk_id（uuid4）字典序——无关键词命中时融合排序被随机 id 顺序污染（实测向量最差的块排到第 2）。现 kw=0 不进关键词路；关键词并列按向量序。另：正文完全相同的块沿融合序只留最好的一条。
2. **预选按检索名次取**（executor `candidates_from_hits` + `ContextBuilder` cb-v2）：原预选对候选再做 `keyword_score>0` 门槛，用户话里没有预置关键词时向量召回的块全部出局（12 个评估 turn 中 3 个预选为空）。现 executor 把融合分挂到候选，ContextBuilder 按分取 ≤cap（仍纯函数，仍只依赖 user_message+index，保 E2）；无分数的降级候选（`_keyword_fallback`）保留关键词规则。`window_params.material_ranking` 记录走了哪条路。
3. **跨来源去重**（`query_material`）：工具读本轮 `turn_context`（预选 + 之前工具结果），已在上下文中的片段只回 `already_in_context`（id+title），正文只发一次；返回保持检索名次（原按 DB 返回序）。`snippet_refs`/tool 行只记实际下发正文的片段。
4. **评估集扩充**（checks.json checks_version 2）：`retrieval_gold` 3 → 13 条，加入不含关键词的口语问法/追问（`gold_titles` 支持多答案）与 3 条负例（`gold_titles: []`）。`probe_retrieval` 输出 recall@5 / MRR@5 / 预选召回 + 正负例 top-1 余弦（summary `retrieval_probe`）。

**未做 / 已知取舍**：无相关性阈值——预选恒填满 cap（原来关键词命中的轮次只给 1 条，现在给满 3 条，第 2、3 条的相关性取决于真实向量质量）；阈值等负例余弦数据标定后再定。关键词路对 chunk-v1（meta 仅 section）仍为 0 分，接真实文档前需改。retrieval_events 仍只记 RRF 分。

# 企业知识库问答智能体架构设计说明书

本文档记录 `enterprise-kb-agent` 的系统架构、关键工程决策，以及从「小团队 MVP」向「中大型企业生产环境」的平滑演进路线。

---

## 1. 为什么复杂业务逻辑不能只做“朴素 RAG”？

在真实企业环境中，员工提问往往涉及**多条件规则、内部黑话、历史版本变更与权限边界**。直接“切块 → 存向量库 → 拼 Prompt”的朴素 RAG 通常会遇到四个致命问题：

1. **文档过时与口径冲突**：同一流程存在 v1.0 与 v2.0 两份文档，若无状态治理和冲突提示，模型会拼凑出错误流程。
2. **专有名词与错误码漏召回**：如 `ERR_4012`、`T+1清分`、`大B客户`，纯语义向量检索很容易把字面精准匹配排到后面。
3. **表格与上下文截断**：企业业务规则大量写在 Word 表格或长段落中，固定 500 字切块会导致表头丢失或上下文断裂。
4. **越权泄露与不敢信**：财务/人事敏感文档不能对全员检索可见；且回答如果没有来源文档、章节与负责人溯源，员工不敢按答案执行。

---

## 2. MVP 系统架构图

```mermaid
flowchart TB
    UI["Web 控制台 (HTML/JS)<br/>问答 / 文档治理 / 术语表 / 知识盲区"]
    CLI["CLI 批量导入 (scripts/ingest_dir.py)"]

    subgraph API["FastAPI 应用层 (app/main.py)"]
        R1["/api/documents/*"]
        R2["/api/glossary/*"]
        R3["/api/ask & /api/qa-logs/*"]
    end

    subgraph Ingest["知识接入与治理管道 (app/ingestion/)"]
        P["文档解析器<br/>PDF / DOCX(保留表格) / TXT(UTF-8/GBK)"]
        C["父子分块 + 混合分词<br/>Parent(~1200字) / Child(~350字)"]
        E["批量 Embedding (可选独立端点)"]
    end

    subgraph Agent["Agentic RAG 引擎 (app/agent/ + app/retrieval/)"]
        G["术语表匹配 (Glossary)"]
        RW["Query 改写与多子查询拆解"]
        ACL["ACL + 状态 + 业务域 前置过滤"]
        HYB["混合检索 RRF<br/>BM25 + Cosine Vector -> 聚合回父块"]
        GEN["可信生成与冲突检测<br/>强制 [n] 引用 / 置信度拒答"]
    end

    DB[("SQLite (data/kb.db)<br/>documents / parent_chunks / child_chunks<br/>glossary / qa_logs")]

    UI --> API
    CLI --> Ingest
    R1 --> Ingest --> DB
    R2 --> DB
    R3 --> Agent
    Agent <--> DB
    P --> C --> E
    G --> RW --> ACL --> HYB --> GEN
```

---

## 3. 核心设计细节

### 3.1 文档解析与父子分块（Parent-Child Chunking）
- **Word 表格还原**：`app/ingestion/parser.py` 按 Word XML body 真实顺序遍历段落与表格，将表格渲染为标准 Markdown 表格并与所属 Heading 绑定。
- **父子两级索引**：
  - **Child Chunk (~350 字)**：粒度细、噪声低，用于 BM25 与向量相似度精准命中。
  - **Parent Chunk (~1200 字)**：完整保留段落前后条件与表格全貌；检索命中子块后聚合回所属父块送入大模型。

### 3.2 ACL 前置权限过滤（Pre-filtering）
- 在 `app/storage/db.py` 的 `fetch_authorized_child_chunks` 中，先通过 SQL 过滤 `status = 'active'` 与 `domain`，再逐条校验 `role_has_access(user_role, allowed_roles)`。
- 越权文档在进入 BM25 / 向量矩阵前已被彻底排除，确保**物理层 0 召回**。

### 3.3 混合检索与小语料鲁棒性
- **分词保留业务代码**：`tokenize_text` 先用正则提取 `ERR_4012`、`T+1`、`v2.0` 等代码/标识，再叠加 `jieba.cut_for_search` 中文分词。
- **小库 BM25 保护**：当知识库只有 1~2 份文档时，标准 `BM25Okapi` 的 IDF 可能为 0 或负值；引擎叠加词项覆盖率平滑项，同时剔除零重叠文档，既保证小库召回稳定，又避免无关问题混入 RRF 排序。
- **Embedding 平滑降级**：支持 chat 与 embedding 分离配置；未配置 Embedding 时自动切到 `bm25_only` 并在响应中显式标注 `retrieval_mode`。

### 3.4 置信度拒答与知识盲区闭环
- 当检索为空或最高相关性得分低于 `MIN_RELEVANCE_SCORE` 时，直接拒答并推荐对应业务域的文档 Owner，同时写入 `qa_logs`（`confidence='no_answer'`）。
- 员工点击 👎 纠错也会归集到「知识盲区与反馈」看板，形成 **提问 → 发现盲区 → Owner 补文档 → 准确率提升** 的运营飞轮。

---

## 4. 从小团队 MVP 到中大型企业的演进路线

本 MVP 针对「几人小团队」刻意避免引入重型中间件（零外部 DB 依赖）。当团队扩大到 **50~500+ 人、文档超过 10,000 篇**时，可按以下模块逐一替换而无需重写业务编排层：

| 层次 | 当前 MVP 实现 | 企业规模化升级方案 |
| --- | --- | --- |
| **认证与权限** | 前端下拉模拟角色 (`user_role`) | 接入企业 SSO (飞书 / 钉钉 / 企微 / OIDC)，由服务端 JWT 注入真实部门与角色组 |
| **存储与检索** | SQLite + 内存 BM25 + NumPy 矩阵 | PostgreSQL (`pgvector` + `pg_trgm`) 或 Qdrant + Elasticsearch/OpenSearch（支持千万级原生 ACL 过滤） |
| **精排层** | RRF 融合排序 | 引入 Cross-Encoder Reranker（如 `bge-reranker-v2-m3` 或 Cohere/Jina Rerank API） |
| **文档同步** | 本地文件上传 + CLI 批量导入 | 增加飞书/钉钉/Confluence Webhook 增量同步与定时巡检 |
| **复杂多跳推理** | 单轮查询改写 + 混合检索 | 升级为多步 Tool-Calling Agent（增加只读代码库搜索、数据字典查询、工单查询工具） |
| **质量保障** | 人工反馈 + 盲区面板 | 沉淀 100+ 真实业务 Golden Eval Set，在 CI 中自动评测 Recall@K 与 Faithfulness |

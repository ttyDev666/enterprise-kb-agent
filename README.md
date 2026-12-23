# Enterprise KB Agent (企业业务逻辑知识库问答智能体 MVP)

面向**业务逻辑复杂、小团队快速落地**的企业知识库智能问答系统 MVP。基于 Python + FastAPI + 嵌入式 SQLite，无需额外部署 Milvus/Elasticsearch 即可一键启动，同时完整保留企业级核心能力：

- **本地多格式解析**：支持 `.pdf`、`.docx`（自动保留标题层级与 Word 表格转 Markdown）、`.txt`（UTF-8 / GBK 自动识别）、`.md`，支持 Web 上传与 CLI 批量目录导入。
- **父子分块（Parent-Child Chunking）**：小块精准召回、大块补全上下文，解决复杂规则被切碎导致答偏的问题。
- **混合检索 + 优雅降级**：支持 **BM25（jieba 中文分词 + 错误码/字段名精准保留）+ Dense Vector 余弦相似度 RRF 融合**；若只配置了对话 Key（例如仅 DeepSeek Chat Key）未配置 Embedding API，自动平滑降级为 `BM25 + 术语扩展` 模式运行。
- **文档级 ACL 前置权限过滤**：在检索评分**之前**强制按角色（如 `all` / `finance` / `admin`）、业务域、生效状态（`active` / `deprecated`）过滤，杜绝越权信息泄露。
- **企业术语表（Glossary）**：沉淀公司内部黑话、缩写与指标口径（如 `大B客户`、`T+1清分`、`ERR_4012`），提问时自动匹配并辅助查询改写。
- **可信引用溯源与冲突检测**：强制 `[1][2]` 引用标注直达来源文档、章节、页码、版本与负责人；多文档规则冲突时显式预警；无依据时优雅拒答并推荐负责人。
- **知识盲区运营闭环**：自动记录“拒答/低置信度/员工点踩”的问答日志，便于业务负责人定期补全文档。

---

## 快速启动（3 分钟跑起来）

### 1. 克隆并安装依赖

```bash
git clone https://github.com/ttyDev666/enterprise-kb-agent.git
cd enterprise-kb-agent

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置大模型 API（支持任意 OpenAI 兼容接口）

复制环境变量模板：

```bash
cp .env.example .env
```

编辑 `.env`，按你使用的厂商填写 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`：

| 厂商 | `LLM_BASE_URL` | 推荐 `LLM_MODEL` |
| --- | --- | --- |
| **DeepSeek** | `https://api.deepseek.com/v1` | `deepseek-chat` |
| **通义千问 (DashScope)** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| **OpenAI** | `https://api.openai.com/v1` | `gpt-4o-mini` |
| **硅基流动 / OneAPI 等** | 填入对应 `/v1` 地址 | 填入对应模型名 |

> **关于 Embedding 配置**：DeepSeek 目前不提供 Embedding 接口，你既可以单独填写 `EMBEDDING_BASE_URL` + `EMBEDDING_API_KEY` + `EMBEDDING_MODEL`（如通义千问 `text-embedding-v3`）开启**混合检索**，也可以直接留空，系统会自动以 **BM25 + 术语扩展** 模式正常工作。

### 3. 启动服务

```bash
uvicorn app.main:app --reload --port 8000
```

打开浏览器访问 `http://localhost:8000`：
1. 点击左下角 **「一键导入示例数据」**，立即载入 3 份示例业务文档（订单退款、财务 T+1 清分、差旅报销）和业务术语表。
2. 试着把右上角「当前角色」在 `普通员工 (all)` 和 `财务 (finance)` 之间切换，再提问 **「T+1清分在什么时间执行？」**，即可直观体验 ACL 权限隔离效果。

### 4. 批量导入本地文档目录（CLI）

如果你本地已经有一个文件夹存放了大量 PDF / Word / TXT：

```bash
python scripts/ingest_dir.py ./your_docs_folder \
  --domain "订单与售后" \
  --version "v2.0" \
  --owner "张三" \
  --roles "all" \
  --recursive
```

### 5. Docker 一键运行（可选）

```bash
cp .env.example .env  # 填入你的 API Key
docker compose up -d --build
```

---

## 目录结构

```text
enterprise-kb-agent/
├── app/
│   ├── main.py                # FastAPI 路由与静态 Web UI 入口
│   ├── config.py              # Pydantic 环境变量配置（LLM 与 Embedding 独立可配）
│   ├── models.py              # 请求 / 响应数据结构
│   ├── storage/db.py          # SQLite 存储、ACL 前置过滤、术语表与问答审计日志
│   ├── ingestion/
│   │   ├── parser.py          # PDF / Word(含表格转 Markdown) / TXT(UTF-8/GBK) 解析器
│   │   ├── chunker.py         # 父子分块 + 中英文/错误码分词器
│   │   └── pipeline.py        # SHA-256 去重、解析、切片、向量化、原子落库
│   ├── retrieval/engine.py    # 混合检索（BM25 + Dense Vector RRF + 父块聚合）
│   ├── llm/client.py          # OpenAI 兼容接口封装（查询改写 + 严引用生成 + 冲突检测）
│   ├── agent/rag_agent.py     # 智能体主链路编排与置信度拒答门控
│   └── static/                # 零构建前端控制台 (HTML / CSS / JS)
├── scripts/ingest_dir.py      # 本地文件夹批量导入工具
├── sample_docs/               # 3 份示例企业业务文档（含 ACL 隔离演示）
├── docs/ARCHITECTURE.md       # 完整架构设计与后续演进路线
├── tests/test_kb_agent.py     # 自动化测试套件
├── Dockerfile
└── docker-compose.yml
```

---

## 核心 API 一览

| 方法与路径 | 说明 |
| --- | --- |
| `GET /api/status` | 查看模型/向量状态、文档数、术语数、知识盲区统计 |
| `POST /api/documents/upload` | 上传本地 PDF / DOCX / TXT / MD 并解析入库 |
| `GET /api/documents` | 查询文档列表（支持按业务域/状态筛选） |
| `PATCH /api/documents/{id}` | 修改文档状态（`active`/`deprecated`）、版本、负责人、ACL 角色 |
| `DELETE /api/documents/{id}` | 删除文档及其分块索引 |
| `GET/POST/DELETE /api/glossary` | 维护企业业务术语表 |
| `POST /api/ask` | 发起带 ACL 权限过滤、术语扩展、引用溯源的业务问答 |
| `POST /api/qa-logs/{id}/feedback` | 提交 👍/👎 反馈与纠错备注 |
| `GET /api/qa-logs?gaps_only=true` | 查询知识盲区与差评清单 |
| `POST /api/demo/seed` | 一键导入示例文档与术语表 |

---

## 运行自动化测试

```bash
pytest -v
```

完整架构设计与从“几人小团队 MVP”平滑演进到“百人级企业生产架构”的方案请见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

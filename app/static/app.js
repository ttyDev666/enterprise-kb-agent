const $ = (sel) => document.querySelector(sel);

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatSimpleMarkdown(text) {
  let html = esc(text);
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\[(\d+)\]/g, '<span class="pill pill-blue">[$1]</span>');
  return html;
}

async function api(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `请求失败 (${resp.status})`);
  }
  return data;
}

// ------------------------------------------------------------------
// Navigation
// ------------------------------------------------------------------
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    $(`#tab-${tab}`).classList.add("active");
    if (tab === "docs") loadDocuments();
    if (tab === "glossary") loadGlossary();
    if (tab === "ops") loadOpsLogs();
  });
});

// ------------------------------------------------------------------
// System Status & Filters
// ------------------------------------------------------------------
async function refreshStatus() {
  const s = await api("/api/status");
  const llmEl = $("#statLlm");
  llmEl.textContent = s.llm_enabled ? s.llm_model : "未配置Key(检索模式)";
  llmEl.className = "pill " + (s.llm_enabled ? "pill-green" : "pill-amber");

  const embEl = $("#statEmb");
  embEl.textContent = s.embeddings_enabled ? "混合(Vector+BM25)" : "BM25+术语";
  embEl.className = "pill " + (s.embeddings_enabled ? "pill-green" : "pill-blue");

  $("#statDocs").textContent = `${s.active_document_count} / ${s.document_count}`;
  $("#statTerms").textContent = s.glossary_count;
  $("#statGaps").textContent = s.knowledge_gap_count;

  // Sync dynamic domain dropdown
  const domainSel = $("#qaDomain");
  const prevDomain = domainSel.value;
  domainSel.innerHTML = '<option value="">全部业务域</option>' +
    s.domains.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
  if (s.domains.includes(prevDomain)) domainSel.value = prevDomain;

  // Sync dynamic role dropdown
  const roleSel = $("#qaRole");
  const prevRole = roleSel.value;
  const roleLabels = { all: "普通员工 (all)", finance: "财务 (finance)", admin: "管理员 (admin)" };
  roleSel.innerHTML = s.roles
    .map((r) => `<option value="${esc(r)}">${esc(roleLabels[r] || r)}</option>`)
    .join("");
  if (s.roles.includes(prevRole)) roleSel.value = prevRole;
}

$("#seedDemoBtn").addEventListener("click", async () => {
  const btn = $("#seedDemoBtn");
  btn.disabled = true;
  btn.textContent = "正在导入…";
  try {
    const res = await api("/api/demo/seed", { method: "POST" });
    await refreshStatus();
    await loadDocuments();
    await loadGlossary();
    alert(`示例数据导入完成：新增文档 ${res.loaded_docs} 份，业务术语 ${res.glossary_terms} 条。`);
  } catch (err) {
    alert("导入失败：" + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "一键导入示例数据";
  }
});

// ------------------------------------------------------------------
// Q&A
// ------------------------------------------------------------------
function confidenceBadge(conf) {
  const map = {
    high: ["高置信度", "pill-green"],
    medium: ["中置信度", "pill-blue"],
    low: ["低置信度", "pill-amber"],
    no_answer: ["知识缺失(已拒答)", "pill-red"],
  };
  const [label, cls] = map[conf] || [conf, ""];
  return `<span class="pill ${cls}">${label}</span>`;
}

function renderQACard(res) {
  const empty = $("#qaEmpty");
  if (empty) empty.remove();

  const termsHtml = res.matched_terms.length
    ? `<span class="pill pill-blue">命中术语: ${res.matched_terms.map((t) => esc(t.term)).join("、")}</span>`
    : "";

  const rewriteHtml = res.rewritten_queries.length > 1
    ? `<span class="pill">扩展查询 ×${res.rewritten_queries.length}</span>`
    : "";

  const conflictHtml = res.has_conflict
    ? `<div class="conflict-banner"><strong>⚠️ 检测到文档规则冲突：</strong>${esc(res.conflict_note || "检索到的多份文档口径不一致，请核对版本与负责人。")}</div>`
    : "";

  const citationsHtml = res.citations.length
    ? `<div class="citations-box">
        <div class="muted"><strong>引用来源（共 ${res.citations.length} 条）</strong></div>
        ${res.citations
          .map(
            (c) => `
          <div class="citation-item">
            <div class="citation-head">
              <span>[${c.index}] ${esc(c.filename)} · ${esc(c.section_title)}${c.page_num ? ` · 第${c.page_num}页` : ""}</span>
              <span class="muted">${esc(c.domain)} | ${esc(c.version)} | 负责人: ${esc(c.owner)}</span>
            </div>
            <div class="citation-snippet">${esc(c.snippet)}</div>
          </div>`
          )
          .join("")}
      </div>`
    : "";

  const card = document.createElement("article");
  card.className = "qa-card";
  card.innerHTML = `
    <div class="qa-question">
      <span>Q：${esc(res.question)}</span>
      ${confidenceBadge(res.confidence)}
    </div>
    <div class="qa-meta-bar">
      <span class="pill">检索模式: ${esc(res.retrieval_mode)}</span>
      ${termsHtml}
      ${rewriteHtml}
    </div>
    ${conflictHtml}
    <div class="answer-body">${formatSimpleMarkdown(res.answer)}</div>
    ${citationsHtml}
    <div class="feedback-row">
      <span class="muted">这个回答有帮助吗？</span>
      <button class="btn-sm fb-btn" data-rating="1">👍 准确有帮助</button>
      <button class="btn-sm fb-btn" data-rating="-1">👎 有误/缺资料(记入盲区)</button>
      <span class="muted fb-status"></span>
    </div>
  `;

  card.querySelectorAll(".fb-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const rating = Number(btn.dataset.rating);
      let note = "";
      if (rating === -1) {
        note = prompt("可选：请简述哪里不准确或缺少哪块业务文档？") || "";
      }
      await api(`/api/qa-logs/${res.log_id}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rating, note }),
      });
      card.querySelector(".fb-status").textContent = rating === 1 ? "已记录好评" : "已归入知识盲区清单";
      refreshStatus();
    });
  });

  const feed = $("#qaFeed");
  feed.prepend(card);
}

async function submitQuestion(text) {
  const question = text.trim();
  if (!question) return;
  const btn = $("#askBtn");
  btn.disabled = true;
  btn.textContent = "检索思考中…";
  try {
    const res = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        user_role: $("#qaRole").value || "all",
        domain: $("#qaDomain").value || null,
        include_deprecated: $("#qaIncludeDeprecated").checked,
      }),
    });
    renderQACard(res);
    $("#questionInput").value = "";
    refreshStatus();
  } catch (err) {
    alert("提问失败：" + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "发送提问";
  }
}

$("#askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion($("#questionInput").value);
});

$("#questionInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuestion($("#questionInput").value);
  }
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#questionInput").value = chip.dataset.q;
    submitQuestion(chip.dataset.q);
  });
});

// ------------------------------------------------------------------
// Documents Management
// ------------------------------------------------------------------
async function loadDocuments() {
  const docs = await api("/api/documents");
  const tbody = $("#docsTableBody");
  if (!docs.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="muted">暂无文档，请先上传或点击左下角导入示例数据。</td></tr>';
    return;
  }
  tbody.innerHTML = docs
    .map(
      (d) => `
    <tr>
      <td><strong>${esc(d.filename)}</strong><div class="muted">${esc(d.updated_at.slice(0, 10))}</div></td>
      <td>${esc(d.domain)}</td>
      <td>${esc(d.version)}</td>
      <td><span class="pill ${d.status === "active" ? "pill-green" : "pill-amber"}">${d.status === "active" ? "生效中" : "已废弃"}</span></td>
      <td>${esc(d.owner)}</td>
      <td>${esc(d.allowed_roles.join(", "))}</td>
      <td>${d.parent_chunk_count} / ${d.child_chunk_count}</td>
      <td>
        <button class="btn-sm toggle-doc-btn" data-id="${d.id}" data-next="${d.status === "active" ? "deprecated" : "active"}">
          ${d.status === "active" ? "标记废弃" : "恢复生效"}
        </button>
        <button class="btn-danger-sm del-doc-btn" data-id="${d.id}">删除</button>
      </td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".toggle-doc-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/documents/${btn.dataset.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: btn.dataset.next }),
      });
      await loadDocuments();
      await refreshStatus();
    });
  });

  tbody.querySelectorAll(".del-doc-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("确认删除该文档及其所有索引分块？")) return;
      await api(`/api/documents/${btn.dataset.id}`, { method: "DELETE" });
      await loadDocuments();
      await refreshStatus();
    });
  });
}

$("#uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("#docFile").files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("domain", $("#docDomain").value);
  fd.append("version", $("#docVersion").value);
  fd.append("owner", $("#docOwner").value);
  fd.append("allowed_roles", $("#docRoles").value);

  const btn = $("#uploadBtn");
  const msg = $("#uploadMsg");
  btn.disabled = true;
  msg.textContent = "正在解析与构建索引…";
  try {
    const doc = await api("/api/documents/upload", { method: "POST", body: fd });
    msg.textContent = `入库成功：${doc.filename}（${doc.parent_chunk_count} 父块 / ${doc.child_chunk_count} 子块）`;
    $("#docFile").value = "";
    await loadDocuments();
    await refreshStatus();
  } catch (err) {
    msg.textContent = "失败：" + err.message;
  } finally {
    btn.disabled = false;
  }
});

$("#refreshDocsBtn").addEventListener("click", loadDocuments);

// ------------------------------------------------------------------
// Glossary
// ------------------------------------------------------------------
async function loadGlossary() {
  const list = await api("/api/glossary");
  const tbody = $("#glossaryTableBody");
  if (!list.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">暂无术语记录。</td></tr>';
    return;
  }
  tbody.innerHTML = list
    .map(
      (g) => `
    <tr>
      <td><strong>${esc(g.term)}</strong></td>
      <td>${esc(g.aliases.join("、") || "-")}</td>
      <td>${esc(g.definition)}</td>
      <td>${esc(g.domain)}</td>
      <td>${esc(g.owner)}</td>
      <td><button class="btn-danger-sm del-term-btn" data-id="${g.id}">删除</button></td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".del-term-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/glossary/${btn.dataset.id}`, { method: "DELETE" });
      await loadGlossary();
      await refreshStatus();
    });
  });
}

$("#glossaryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const aliases = $("#termAliases")
    .value.split(/[,，]/)
    .map((s) => s.trim())
    .filter(Boolean);
  await api("/api/glossary", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      term: $("#termName").value,
      aliases,
      definition: $("#termDefinition").value,
      domain: $("#termDomain").value,
      owner: $("#termOwner").value,
    }),
  });
  $("#termName").value = "";
  $("#termAliases").value = "";
  $("#termDefinition").value = "";
  $("#glossaryMsg").textContent = "术语已保存并立即生效。";
  await loadGlossary();
  await refreshStatus();
});

// ------------------------------------------------------------------
// Ops & Knowledge Gaps
// ------------------------------------------------------------------
async function loadOpsLogs() {
  const gapsOnly = $("#opsGapsOnly").checked;
  const rows = await api(`/api/qa-logs?gaps_only=${gapsOnly}`);
  const tbody = $("#opsTableBody");
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">暂无记录。</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map(
      (r) => `
    <tr>
      <td class="muted">${esc(r.created_at.replace("T", " ").slice(0, 16))}</td>
      <td><strong>${esc(r.question)}</strong></td>
      <td>${esc(r.user_role)} / ${esc(r.domain_filter || "全业务域")}</td>
      <td>${confidenceBadge(r.confidence)}</td>
      <td>${r.has_conflict ? '<span class="pill pill-amber">有冲突</span>' : "-"}</td>
      <td>
        ${r.feedback === 1 ? "👍" : r.feedback === -1 ? "👎" : "-"}
        ${r.feedback_note ? `<div class="muted">${esc(r.feedback_note)}</div>` : ""}
      </td>
    </tr>`
    )
    .join("");
}

$("#opsGapsOnly").addEventListener("change", loadOpsLogs);
$("#refreshOpsBtn").addEventListener("click", loadOpsLogs);

// Initial load
refreshStatus();

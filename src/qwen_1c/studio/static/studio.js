/* global fetch */
(() => {
  const $ = (sel) => document.querySelector(sel);
  const state = { config: null, overview: null, activeJobId: null, pollTimer: null };

  function toast(msg, err = false) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.toggle("err", !!err);
    el.classList.add("show");
    setTimeout(() => el.classList.remove("show"), 3200);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data;
    try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
    if (!res.ok) {
      const detail = data.detail || data.message || res.statusText;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function esc(v) { return String(v ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;"); }

  function fmtBytes(n) {
    if (!n) return "0 B";
    const u = ["B", "KB", "MB", "GB"];
    let i = 0;
    let x = n;
    while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
    return `${x.toFixed(i ? 1 : 0)} ${u[i]}`;
  }

  function setTabs() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`#panel-${btn.dataset.tab}`).classList.add("active");
      });
    });
  }

  function field(id, label, value, type = "text") {
    const v = value ?? "";
    if (type === "checkbox") {
      return `<label class="field check"><input type="checkbox" id="${esc(id)}" ${v ? "checked" : ""}/><span>${esc(label)}</span></label>`;
    }
    if (type === "number") {
      return `<label class="field"><span>${esc(label)}</span><input type="number" step="any" id="${esc(id)}" value="${esc(v)}" /></label>`;
    }
    return `<label class="field"><span>${esc(label)}</span><input type="text" id="${esc(id)}" value="${esc(v)}" /></label>`;
  }

  function renderOverview(o) {
    const g = o.gpu || {};
    const gpuText = g.available
      ? `${g.name} · ${g.memory_used_mb}/${g.memory_total_mb} MiB · ${g.utilization}% · ${g.temperature_c}°C`
      : "GPU не найден";
    $("#gpuPill").textContent = gpuText;
    $("#gpuPill").className = "pill " + (g.available ? "ok" : "warn");

    const d = o.dataset;
    const m = o.model;
    const a = o.artifacts;
    $("#overviewGrid").innerHTML = `
      <div class="card third"><h2>Модель HF</h2><div class="value">${esc(m.name || "—")}</div><div class="sub">${esc(m.runtime_key || "")}</div></div>
      <div class="card third"><h2>Датасет (raw)</h2><div class="value">${esc(d.raw_lines)} строк</div><div class="sub">${esc(d.raw.length)} файл(ов)</div></div>
      <div class="card third"><h2>Train / Eval</h2><div class="value">${esc(d.train_messages)} / ${esc(d.eval_messages)}</div><div class="sub">messages jsonl</div></div>
      <div class="card"><h2>Адаптер</h2><div class="value">${a.adapter.exists ? "есть" : "нет"}</div><div class="sub">${esc(a.adapter.path)} · ${fmtBytes(a.adapter.bytes)}</div></div>
      <div class="card"><h2>Чекпоинты</h2><div class="value">${esc(a.output.files)} файл(ов)</div><div class="sub">${esc(a.output.path)} · ${fmtBytes(a.output.bytes)}</div></div>
      <div class="card wide"><h2>Корень</h2><div class="value" style="font-size:0.95rem;font-family:var(--mono)">${esc(o.root)}</div>
        <div class="sub">конфиг: ${esc(o.config_path)} · карта HTML: ${o.docs.map_html ? "да" : "нет"}</div></div>
    `;
  }

  function renderModelForm(cfg, effectivePrompt) {
    const m = cfg.model || {};
    $("#modelForm").innerHTML = [
      field("m_name", "HF model name", m.name),
      field("m_runtime", "LM Studio runtime key", m.runtime_key),
      field("m_seq", "max_seq_length", m.max_seq_length, "number"),
      field("m_4bit", "load_in_4bit", !!m.load_in_4bit, "checkbox"),
      field("m_off", "offload_embedding", !!m.offload_embedding, "checkbox"),
      field("m_fft", "full_finetuning", !!m.full_finetuning, "checkbox"),
      '<label class="field"><span>System prompt (fallback)</span><textarea id="m_system" rows="4"></textarea></label>',
      field("m_no_system", "Disable default system prompt", effectivePrompt === null, "checkbox"),
    ].join("");
    $("#m_system").value = effectivePrompt ?? "";
    $("#m_system").disabled = effectivePrompt === null;
    $("#m_no_system").onchange = () => { $("#m_system").disabled = $("#m_no_system").checked; };
  }

  function renderTrainForm(cfg) {
    const t = cfg.train || {};
    const l = cfg.lora || {};
    $("#trainForm").innerHTML = [
      field("t_steps", "max_steps", t.max_steps, "number"),
      field("t_lr", "learning_rate", t.learning_rate, "number"),
      field("t_bs", "per_device_train_batch_size", t.per_device_train_batch_size, "number"),
      field("t_ga", "gradient_accumulation_steps", t.gradient_accumulation_steps, "number"),
      field("t_warm", "warmup_steps", t.warmup_steps, "number"),
      field("t_out", "output_dir", t.output_dir),
      field("l_r", "lora r", l.r, "number"),
      field("l_alpha", "lora_alpha", l.lora_alpha, "number"),
    ].join("");
  }

  function renderExportForm(cfg) {
    const e = cfg.export || {};
    $("#exportForm").innerHTML = [
      field("e_adapter", "adapter_dir", e.adapter_dir),
      field("e_merged", "merged_dir", e.merged_dir),
      field("e_gguf", "gguf_dir", e.gguf_dir),
      field("e_quant", "gguf_quant", e.gguf_quant),
    ].join("");
  }

  function renderDataset(o) {
    const block = (title, rows) => {
      if (!rows.length) return `<p class="hint">${esc(title)}: пусто</p>`;
      const body = rows.map((r) =>
        `<tr><td class="mono">${esc(r.path)}</td><td>${esc(r.lines)}</td><td>${fmtBytes(r.bytes)}</td></tr>`
      ).join("");
      return `<h3 style="margin:12px 0 6px;font-size:0.95rem">${esc(title)}</h3>
        <table><thead><tr><th>Файл</th><th>Строк</th><th>Размер</th></tr></thead><tbody>${body}</tbody></table>`;
    };
    const d = o.dataset;
    $("#datasetTables").innerHTML =
      block("data/raw", d.raw) +
      block("data/samples", d.samples) +
      block("data/processed", d.processed) +
      `<p class="hint" style="margin-top:12px">train_messages=${esc(d.train_messages)}, eval_messages=${esc(d.eval_messages)}, rendered train.jsonl=${esc(d.train_rendered)}</p>`;
  }

  function renderJobs(jobs) {
    if (!jobs.length) {
      $("#jobsTable").innerHTML = `<p class="hint">Пока нет запусков</p>`;
      return;
    }
    const rows = jobs.map((j) => {
      const when = new Date((j.started_at || j.created_at) * 1000).toLocaleString();
      return `<tr>
        <td class="mono">${esc(j.id)}</td>
        <td>${esc(j.kind)}</td>
        <td>${esc(j.status)}</td>
        <td>${esc(when)}</td>
        <td><button class="btn ghost" data-open-job="${esc(j.id)}">лог</button></td>
      </tr>`;
    }).join("");
    $("#jobsTable").innerHTML = `<table><thead><tr><th>ID</th><th>Тип</th><th>Статус</th><th>Старт</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
    document.querySelectorAll("[data-open-job]").forEach((b) => {
      b.addEventListener("click", () => {
        state.activeJobId = b.dataset.openJob;
        watchJob(state.activeJobId);
      });
    });
  }

  async function refreshAll() {
    const [ov, cfg, jobs] = await Promise.all([
      api("/api/overview"),
      api("/api/config"),
      api("/api/jobs"),
    ]);
    state.overview = ov;
    state.config = cfg.data;
    $("#rawYaml").value = cfg.raw;
    renderOverview(ov);
    renderModelForm(cfg.data, cfg.system_prompt);
    renderTrainForm(cfg.data);
    renderExportForm(cfg.data);
    renderDataset(ov);
    renderJobs(jobs.jobs || []);
    const running = (jobs.jobs || []).find((j) => j.status === "running");
    if (running) {
      state.activeJobId = running.id;
      $("#jobPill").textContent = `${running.kind}: running`;
      $("#jobPill").className = "pill warn";
      watchJob(running.id);
    } else {
      $("#jobPill").textContent = "заданий нет";
      $("#jobPill").className = "pill";
    }
  }

  async function patchConfig(mutator) {
    const cfg = structuredClone(state.config);
    mutator(cfg);
    const res = await api("/api/config", { method: "PUT", body: JSON.stringify({ data: cfg }) });
    state.config = res.data;
    toast("Конфиг сохранён");
    await refreshAll();
  }

  async function startJob(kind, payload = {}) {
    if ((kind === "train" || kind === "export") && !window.confirm("Heavy local operation. Continue?")) return;
    if (kind === "train" || kind === "export") payload.confirm = true;
    try {
      const job = await api(`/api/jobs/${kind}`, { method: "POST", body: JSON.stringify(payload) });
      state.activeJobId = job.id;
      toast(`Запущено: ${kind} (${job.id})`);
      watchJob(job.id);
      await refreshAll();
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function watchJob(id) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    const tick = async () => {
      try {
        const job = await api(`/api/jobs/${esc(id)}`);
        const log = await api(`/api/jobs/${esc(id)}/log?tail=300`);
        $("#jobLog").textContent = log.log || "(пусто)";
        $("#jobPill").textContent = `${job.kind}: ${job.status}`;
        $("#jobPill").className = "pill " + (job.status === "running" ? "warn" : job.status === "ok" ? "ok" : "warn");
        if (job.status !== "running") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          await refreshAll();
        }
      } catch (e) {
        clearInterval(state.pollTimer);
        toast(e.message, true);
      }
    };
    await tick();
    state.pollTimer = setInterval(tick, 2000);
  }

  function bind() {
    setTabs();

    $("#saveModelBtn").onclick = () => {
      if (!$("#m_no_system").checked && !$("#m_system").value.trim()) return toast("System prompt must not be empty; disable it explicitly instead.", true);
      return patchConfig((cfg) => {
        cfg.model = cfg.model || {};
        cfg.model.name = $("#m_name").value.trim();
        cfg.model.runtime_key = $("#m_runtime").value.trim();
        cfg.model.max_seq_length = Number($("#m_seq").value);
        cfg.model.load_in_4bit = $("#m_4bit").checked;
        cfg.model.offload_embedding = $("#m_off").checked;
        cfg.model.full_finetuning = $("#m_fft").checked;
        cfg.prompt = {system: $("#m_no_system").checked ? null : $("#m_system").value};
      });
    };

    $("#saveTrainBtn").onclick = () => patchConfig((cfg) => {
      cfg.train = cfg.train || {};
      cfg.lora = cfg.lora || {};
      cfg.train.max_steps = Number($("#t_steps").value);
      cfg.train.learning_rate = Number($("#t_lr").value);
      cfg.train.per_device_train_batch_size = Number($("#t_bs").value);
      cfg.train.gradient_accumulation_steps = Number($("#t_ga").value);
      cfg.train.warmup_steps = Number($("#t_warm").value);
      cfg.train.output_dir = $("#t_out").value.trim();
      cfg.lora.r = Number($("#l_r").value);
      cfg.lora.lora_alpha = Number($("#l_alpha").value);
    });

    $("#saveExportBtn").onclick = () => patchConfig((cfg) => {
      cfg.export = cfg.export || {};
      cfg.export.adapter_dir = $("#e_adapter").value.trim();
      cfg.export.merged_dir = $("#e_merged").value.trim();
      cfg.export.gguf_dir = $("#e_gguf").value.trim();
      cfg.export.gguf_quant = $("#e_quant").value.trim();
    });

    $("#saveRawBtn").onclick = async () => {
      try {
        await api("/api/config", { method: "PUT", body: JSON.stringify({ raw: $("#rawYaml").value }) });
        toast("YAML сохранён");
        await refreshAll();
      } catch (e) { toast(e.message, true); }
    };
    $("#reloadRawBtn").onclick = () => refreshAll();

    $("#prepareBtn").onclick = () => startJob("prepare");
    $("#refreshDataBtn").onclick = () => refreshAll();
    $("#trainBtn").onclick = () => startJob("train");
    $("#mapBtn").onclick = () => startJob("map");
    $("#stopBtn").onclick = async () => {
      if (!state.activeJobId) return toast("Нет активного задания", true);
      try {
        await api(`/api/jobs/${state.activeJobId}/stop`, { method: "POST", body: "{}" });
        toast("Остановка…");
        await refreshAll();
      } catch (e) { toast(e.message, true); }
    };

    document.querySelectorAll("[data-export]").forEach((b) => {
      b.addEventListener("click", () => startJob("export", { mode: b.dataset.export }));
    });
  }

  bind();
  refreshAll().catch((e) => toast(e.message, true));
  setInterval(() => {
    if (!state.pollTimer) refreshAll().catch(() => {});
  }, 15000);
})();

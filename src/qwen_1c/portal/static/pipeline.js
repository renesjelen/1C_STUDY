(() => {
  const stagesEl = document.getElementById("stages");
  const logEl = document.getElementById("log");
  const currentEl = document.getElementById("current");
  const connEl = document.getElementById("conn");
  const runMeta = document.getElementById("runMeta");
  const btnStop = document.getElementById("btnStop");

  const liveFocus = document.getElementById("liveFocus");
  const livePhase = document.getElementById("livePhase");
  const livePhaseDetail = document.getElementById("livePhaseDetail");
  const liveStepLabel = document.getElementById("liveStepLabel");
  const liveStep = document.getElementById("liveStep");
  const liveLoss = document.getElementById("liveLoss");
  const liveVram = document.getElementById("liveVram");
  const liveVramBar = document.getElementById("liveVramBar");
  const liveGpuExtra = document.getElementById("liveGpuExtra");
  const livePct = document.getElementById("livePct");
  const livePctBar = document.getElementById("livePctBar");
  const liveRun = document.getElementById("liveRun");
  const liveCpu = document.getElementById("liveCpu");
  const liveCpuBar = document.getElementById("liveCpuBar");
  const liveCpuExtra = document.getElementById("liveCpuExtra");
  const liveRam = document.getElementById("liveRam");
  const liveRamBar = document.getElementById("liveRamBar");
  const liveRamExtra = document.getElementById("liveRamExtra");
  const liveDisk = document.getElementById("liveDisk");
  const liveDiskBar = document.getElementById("liveDiskBar");
  const liveDiskExtra = document.getElementById("liveDiskExtra");
  const liveTemps = document.getElementById("liveTemps");
  const liveTempsExtra = document.getElementById("liveTempsExtra");
  const liveError = document.getElementById("liveError");
  const liveHb = document.getElementById("liveHb");
  const speedChips = document.getElementById("speedChips");
  const stackList = document.getElementById("stackList");
  /** Log tail cursor — must NOT use char-length on sliding ?tail=N window. */
  let logCursor = { runId: null, lastLine: "", seeded: false };
  const seenLogKeys = new Set();

  const statusRu = {
    idle: "ожидание",
    pending: "ожидание",
    running: "идёт",
    prep: "подготовка",
    ok: "готово",
    error: "ошибка",
    stopped: "стоп",
  };

  let pipeline = { stages: [], current_stage: null, active: null, live: null, busy: false };
  const lines = [];

  /** Client-side gates (works even if portal process still has old API). */
  const CLIENT_REQUIRES = {
    weights_ready: [],
    verify: [],
    smoke: [["weights_ready", "verify"]],
    full_qlora: [["smoke"]],
    eval_probes: [["smoke", "full_qlora"]],
    merge: [["full_qlora"]],
    gguf_quant: [["merge"]],
  };

  function stageStatusMap() {
    const m = {};
    (pipeline.stages || []).forEach((s) => {
      m[s.id] = s.status || "idle";
    });
    return m;
  }

  /** Per-stage progress 0..100 for sidebar + overall «Прогресс». */
  function stageProgressPct(s) {
    const st = s.status || "idle";
    if (st === "ok") return 100;
    // prep = чеклист/заглушка, не финиш стадии
    if (st === "prep") return 15;
    if (st === "error" || st === "stopped") return 0;
    if (st === "running") {
      const live = pipeline.live || {};
      if (live.stage === s.id || pipeline.current_stage === s.id) {
        const p = live.progress_pct;
        if (p != null && !Number.isNaN(Number(p))) return Math.max(0, Math.min(100, Number(p)));
      }
      return 5;
    }
    return 0;
  }

  function pipelineProgressPct() {
    const stages = pipeline.stages || [];
    if (!stages.length) return null;
    const live = pipeline.live || {};
    const act = pipeline.active;
    const running =
      (act && act.alive && act.stage) ||
      (live.stage_status === "running" && live.stage) ||
      null;
    if (running) {
      const cur = stages.find((s) => s.id === running);
      if (cur) return stageProgressPct(cur);
      const p = live.progress_pct;
      if (p != null) return Math.max(0, Math.min(100, Number(p)));
    }
    const done = stages.filter((s) => (s.status || "idle") === "ok").length;
    return Math.round((100 * done) / stages.length);
  }

  function resolveStartGate(stage) {
    const act = pipeline.active;
    if ((act && act.alive) || pipeline.busy) {
      const cur = (act && act.stage) || pipeline.current_stage || "?";
      return { can: false, reason: `идёт «${cur}» — дождитесь окончания или Стоп` };
    }
    if (stage && typeof stage.can_start === "boolean") {
      return {
        can: !!stage.can_start,
        reason: stage.start_blocked_reason || (stage.can_start ? "" : "старт запрещён"),
      };
    }
    const statuses = stageStatusMap();
    if ((stage.status || "idle") === "running") {
      return { can: false, reason: "эта стадия уже running" };
    }
    const groups = CLIENT_REQUIRES[stage.id];
    if (groups) {
      for (const group of groups) {
        if (!group.length) continue;
        if (!group.some((id) => statuses[id] === "ok")) {
          return { can: false, reason: "нужен ok: " + group.join(" или ") };
        }
      }
    }
    return { can: true, reason: "" };
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }

  function setBar(el, pct) {
    if (!el) return;
    const v = Math.min(100, Math.max(0, Number(pct) || 0));
    // flush left at 0%; avoid subpixel “gap” when tiny
    el.style.width = v <= 0 ? "0%" : `${v}%`;
    el.style.left = "0";
    el.style.marginLeft = "0";
  }

  function isProgressNoise(msg) {
    const m = String(msg || "");
    if (/Loading weights:\s+\d+%/i.test(m)) return false; // keep milestones via filter below
    // Triton/MSVC compile chatter blows the journal and breaks the right column
    if (/__triton_launcher|triton_launcher\.cp|\.lib\s+и\s+объект|Creating library/i.test(m))
      return true;
    if (/AppData\\Local\\Temp\\tmp\w+[\\/]__triton/i.test(m)) return true;
    return (
      (/\d+%\|/.test(m) && /it\/s/.test(m)) ||
      (/Tokenizing|Truncating|Converting|Adding EOS/i.test(m) && /\d+%/.test(m))
    );
  }

  function shouldShowEvent(ev) {
    const level = ev.level || "info";
    if (level === "train" || level === "error" || level === "warn" || level === "info") return true;
    const msg = ev.message || "";
    if (/\[итог\]|можно жать|нельзя жать|результат=(УСПЕХ|ПРОВАЛ|СТОП)/i.test(msg))
      return true;
    // Export / probes milestones — same stream the agent watches
    if (
      /^(GGUF |MERGE |TEXT_HF|PROBE |\[probe\])/i.test(msg) ||
      /GGUF progress=/i.test(msg) ||
      /n_tensors\s*=/i.test(msg) ||
      /Model successfully|Model architecture/i.test(msg)
    )
      return true;
    if (/Traceback|CUDA out of memory|SMOKE mode|Trainer:|trainable|READY|error|Обучение/i.test(msg))
      return true;
    if (/Loading weights:\s+(0|25|50|75|100)%/i.test(msg)) return true;
    if (isProgressNoise(msg)) return false;
    if (level === "log") return !isProgressNoise(msg) && msg.length < 280;
    return true;
  }

  function pushLog(ev) {
    if (!shouldShowEvent(ev)) return;
    const t = new Date((ev.ts || Date.now() / 1000) * 1000).toLocaleTimeString();
    const cls = `e-${ev.level || "info"}`;
    const msg = `[${t}] [${ev.stage || "?"}] ${ev.message || ""}`;
    lines.push(`<span class="${esc(cls)}">${esc(msg)}</span>`);
    if (lines.length > 400) lines.splice(0, lines.length - 400);
    logEl.innerHTML = lines.join("\n");
    logEl.scrollTop = logEl.scrollHeight;
  }

  function renderLive(live) {
    if (!live) return;
    const stageId = live.stage || pipeline.current_stage || "";
    const isTrain = stageId === "smoke" || stageId === "full_qlora";
    const focus =
      live.focus ||
      live.phase_detail ||
      live.stage_message ||
      live.progress_line ||
      live.phase ||
      "—";
    if (liveFocus) liveFocus.textContent = String(focus).slice(0, 240);
    livePhase.textContent = live.phase || "—";
    livePhaseDetail.textContent = live.phase_detail || live.stage_message || "";
    const maxS = live.max_steps;
    const step = live.step;
    if (liveStepLabel) {
      liveStepLabel.textContent = isTrain
        ? "Шаг"
        : stageId === "gguf_quant"
          ? "Тензор / размер"
          : stageId === "merge"
            ? "Шард"
            : stageId === "eval_probes"
              ? "Probe"
              : "Юнит";
    }
    if (step != null) {
      liveStep.textContent = `${step}${maxS != null ? " / " + maxS : ""}`;
    } else if (live.phase_detail && /size_gb=([\d.]+)\/([\d.]+)/.test(live.phase_detail)) {
      const m = live.phase_detail.match(/size_gb=([\d.]+)\/([\d.]+)/);
      liveStep.textContent = m ? `${m[1]} / ${m[2]} GB` : "—";
    } else if (live.phase_detail && /tensor=(\d+)\/(\d+)/.test(live.phase_detail)) {
      const m = live.phase_detail.match(/tensor=(\d+)\/(\d+)/);
      liveStep.textContent = m ? `${m[1]} / ${m[2]}` : "—";
    } else if (maxS != null) {
      liveStep.textContent = `0 / ${maxS}`;
    } else {
      liveStep.textContent = "—";
    }
    if (live.loss != null) {
      liveLoss.textContent = `loss ${Number(live.loss).toFixed(4)}${
        live.lr != null ? " · lr " + Number(live.lr).toExponential(2) : ""
      }`;
    } else if (!isTrain && live.progress_pct != null) {
      liveLoss.textContent = `${Number(live.progress_pct).toFixed(1)}% стадии`;
    } else {
      liveLoss.textContent = live.lr != null ? `lr ${Number(live.lr).toExponential(2)}` : "";
    }

    const gpu = live.gpu || {};
    if (gpu.ok) {
      liveVram.textContent = `${Math.round(gpu.mem_used_mb)} / ${Math.round(gpu.mem_total_mb)} MiB`;
      setBar(liveVramBar, gpu.mem_pct || 0);
      liveGpuExtra.textContent = [
        gpu.name || "GPU",
        `util ${gpu.util_pct ?? "—"}%`,
        gpu.mem_util_pct != null ? `mem ${gpu.mem_util_pct}%` : null,
        gpu.temp_c != null ? `${gpu.temp_c}°C` : null,
        gpu.power_w != null ? `${Math.round(gpu.power_w)} W` : null,
      ]
        .filter(Boolean)
        .join(" · ");
    } else {
      liveVram.textContent = "n/a";
      setBar(liveVramBar, 0);
      liveGpuExtra.textContent = gpu.error || "";
    }

    const pct = pipelineProgressPct();
    const stages = pipeline.stages || [];
    const doneN = stages.filter((s) => (s.status || "") === "ok").length;
    livePct.textContent = pct != null ? `${Number(pct).toFixed(0)}%` : "—";
    setBar(livePctBar, pct != null ? pct : 0);
    liveRun.textContent = [
      stages.length ? `${doneN}/${stages.length} стадий` : "",
      live.stage || "",
      live.run_id ? `run ${live.run_id}` : "",
      live.stage_status || "",
    ]
      .filter(Boolean)
      .join(" · ");

    const host = live.host || {};
    const cpu = host.cpu || {};
    const ram = host.ram || {};
    const disk = host.disk_d || {};
    if (host.ok) {
      liveCpu.textContent = `${cpu.usage_pct ?? "—"}%`;
      setBar(liveCpuBar, cpu.usage_pct || 0);
      liveCpuExtra.textContent = [
        cpu.name || "",
        cpu.cores_logical != null ? `${cpu.cores_logical} thr` : null,
      ]
        .filter(Boolean)
        .join(" · ");

      liveRam.textContent = `${ram.used_gb ?? "—"} / ${ram.total_gb ?? "—"} GB`;
      setBar(liveRamBar, ram.pct || 0);
      liveRamExtra.textContent = ram.pct != null ? `${ram.pct}%` : "";

      liveDisk.textContent = `${disk.free_gb ?? "—"} GB free`;
      setBar(liveDiskBar, disk.used_pct || 0);
      liveDiskExtra.textContent =
        disk.total_gb != null ? `${disk.total_gb} GB · used ${disk.used_pct}%` : "";

      const parts = [];
      if (gpu.temp_c != null) parts.push(`GPU ${gpu.temp_c}°C`);
      if (cpu.temp_c != null) parts.push(`CPU ${cpu.temp_c}°C`);
      liveTemps.textContent = parts.length ? parts.join(" · ") : "n/a";
      liveTempsExtra.textContent = cpu.temp_c == null ? "CPU temp: no sensor API" : "";
    } else {
      liveCpu.textContent = "n/a";
      liveRam.textContent = "n/a";
      liveDisk.textContent = "n/a";
      liveTemps.textContent = "n/a";
      liveCpuExtra.textContent = host.error || "";
      liveRamExtra.textContent = "";
      liveDiskExtra.textContent = "";
      liveTempsExtra.textContent = "";
      setBar(liveCpuBar, 0);
      setBar(liveRamBar, 0);
      setBar(liveDiskBar, 0);
    }

    if (live.heartbeat_note) {
      liveHb.hidden = false;
      liveHb.textContent = live.heartbeat_note;
    } else if (live.log_silence_sec != null && live.log_silence_sec > 45) {
      liveHb.hidden = false;
      liveHb.textContent = `Лог без новых строк ${Math.round(live.log_silence_sec)}с · live обновляется · GPU util ${
        (live.gpu && live.gpu.util_pct) ?? "—"
      }%`;
    } else {
      liveHb.hidden = true;
      liveHb.textContent = "";
    }

    // full-width throughput grid under stats
    if (speedChips) {
      const r = (host && host.rates) || {};
      const ds = host.disk_sys || {};
      const dd = host.disk_d || {};
      const cells = [];
      const num = (v) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(1));
      cells.push(`<div class="chip">D:↓ ${num(dd.read_mbs ?? r.disk_d_read_mbs)} MB/s</div>`);
      cells.push(`<div class="chip">D:↑ ${num(dd.write_mbs ?? r.disk_d_write_mbs)} MB/s</div>`);
      cells.push(`<div class="chip">disk↓ ${num(ds.read_mbs ?? r.disk_sys_read_mbs)} MB/s</div>`);
      cells.push(`<div class="chip">disk↑ ${num(ds.write_mbs ?? r.disk_sys_write_mbs)} MB/s</div>`);
      cells.push(`<div class="chip">VRAM util ${gpu.mem_util_pct != null ? esc(gpu.mem_util_pct) + "%" : "—"}</div>`);
      cells.push(
        `<div class="chip">PCIe ${
          gpu.pcie_gen != null ? "gen" + esc(gpu.pcie_gen) + " x" + esc(gpu.pcie_width ?? "?") : "—"
        }</div>`
      );
      cells.push(
        `<div class="chip">memclk ${gpu.mem_clock_mhz != null ? esc(gpu.mem_clock_mhz) + " MHz" : "—"}</div>`
      );
      cells.push(
        `<div class="chip">swap ${num(ram.swap_in_mbs)}↓/${num(ram.swap_out_mbs)}↑</div>`
      );
      speedChips.innerHTML = cells.join("");
    }

    if (live.last_error || live.phase === "ошибка") {
      liveError.hidden = false;
      liveError.textContent = live.last_error || live.phase_detail || "ошибка";
    } else {
      liveError.hidden = true;
      liveError.textContent = "";
    }
  }

  function rememberLogKey(key) {
    seenLogKeys.add(key);
    if (seenLogKeys.size > 900) {
      const keep = Array.from(seenLogKeys).slice(-450);
      seenLogKeys.clear();
      keep.forEach((k) => seenLogKeys.add(k));
    }
  }

  function ingestLogLine(ln, stage) {
    if (!ln || !String(ln).trim()) return;
    const text = String(ln).replace(/\r/g, "");
    const key = text.slice(0, 280);
    if (seenLogKeys.has(key)) return;
    const isHb = text.includes("[heartbeat]");
    const isProg = text.includes("[progress]") || text.includes("[train]");
    const isSummary = text.includes("[итог]") || /результат=(УСПЕХ|ПРОВАЛ|СТОП)/.test(text);
    if (isProgressNoise(text) && !isHb && !isProg && !isSummary) return;
    rememberLogKey(key);
    pushLog({
      ts: Date.now() / 1000,
      stage: stage || "smoke",
      level: isSummary
        ? /ПРОВАЛ|нельзя|error/i.test(text)
          ? "error"
          : /СТОП|warn/i.test(text)
            ? "warn"
            : "info"
        : isHb || isProg
          ? "info"
          : /error|traceback/i.test(text)
            ? "error"
            : /loss|step=/i.test(text)
              ? "train"
              : "log",
      message: text.slice(0, 500),
    });
    if (isSummary) refreshPipeline();
  }

  async function pollLogTail() {
    const act = pipeline.active;
    const runId =
      (act && act.run_id) ||
      pipeline.run_id ||
      (pipeline.live && pipeline.live.run_id);
    if (!runId) return;
    if (logCursor.runId !== runId) {
      logCursor = { runId, lastLine: "", seeded: false };
    }
    try {
      const r = await fetch(`/api/logs/${encodeURIComponent(runId)}?tail=120&_=${Date.now()}`, {
        cache: "no-store",
      });
      if (!r.ok) return;
      const data = await r.json();
      const allLines = String(data.log || "")
        .split(/\r?\n/)
        .filter((ln) => ln.length > 0);
      if (!allLines.length) return;

      const stage = (act && act.stage) || pipeline.current_stage || "smoke";

      if (!logCursor.seeded) {
        // First paint: last ~35 lines (avoid flood); then only deltas
        allLines.slice(-35).forEach((ln) => ingestLogLine(ln, stage));
        logCursor.seeded = true;
        logCursor.lastLine = allLines[allLines.length - 1];
        return;
      }

      let idx = -1;
      for (let i = allLines.length - 1; i >= 0; i--) {
        if (allLines[i] === logCursor.lastLine) {
          idx = i;
          break;
        }
      }
      // Sliding tail dropped the cursor line → take a small catch-up window
      const fresh = idx >= 0 ? allLines.slice(idx + 1) : allLines.slice(-12);
      fresh.forEach((ln) => ingestLogLine(ln, stage));
      logCursor.lastLine = allLines[allLines.length - 1];
    } catch (_) {}
  }

  async function pollEvents() {
    try {
      const r = await fetch(`/api/events?limit=40&_=${Date.now()}`, { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      (data.events || []).forEach((ev) => {
        if (!ev || !ev.message) return;
        const key = `ev:${ev.id || ""}:${String(ev.message).slice(0, 200)}`;
        if (seenLogKeys.has(key)) return;
        rememberLogKey(key);
        pushLog(ev);
      });
    } catch (_) {}
  }

  function renderStages() {
    stagesEl.innerHTML = (pipeline.stages || [])
      .map((s) => {
        const st = s.status || "idle";
        const gate = resolveStartGate(s);
        const cls = ["stage", st, gate.can ? "can-start" : "blocked"].join(" ");
        const title = gate.can ? "Запустить стадию" : gate.reason;
        const pct = stageProgressPct(s);
        const pctLabel = st === "ok" ? "100%" : st === "running" ? `${Math.round(pct)}%` : st === "idle" || st === "pending" ? "—" : `${Math.round(pct)}%`;
        return `<li class="${esc(cls)}" data-id="${esc(s.id)}">
          <div class="stage-top">
            <div class="stage-title">${esc(s.title || s.id)}</div>
            <div class="stage-status">${esc(statusRu[st] || st)} · ${esc(pctLabel)}</div>
          </div>
          <div class="stage-meter" aria-hidden="true"><i class="fill" style="width:${pct}%"></i></div>
          <p class="stage-desc">${esc(s.desc || "")}${s.stub ? " · stub" : ""}${s.danger ? " · confirm" : ""}</p>
          ${s.message ? `<p class="stage-msg">${esc(s.message)}</p>` : ""}
          ${!gate.can ? `<p class="stage-gate" title="${esc(gate.reason)}">${esc(gate.reason)}</p>` : ""}
          <button type="button" class="btn primary btn-run" data-stage="${esc(s.id)}"
            title="${esc(title)}" ${gate.can ? "" : "disabled"}>Старт</button>
        </li>`;
      })
      .join("");

    currentEl.textContent = pipeline.current_stage || "—";
    const act = pipeline.active;
    runMeta.textContent = act
      ? `${act.run_id || "?"} · pid ${act.pid || "—"} · ${act.alive ? "alive" : "done"}`
      : "idle";

    if (pipeline.live) renderLive(pipeline.live);

    stagesEl.querySelectorAll(".btn-run").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        startStage(btn.dataset.stage);
      });
    });
  }

  async function refreshPipeline() {
    const r = await fetch("/api/pipeline");
    pipeline = await r.json();
    pipeline.busy = !!(pipeline.busy || (pipeline.active && pipeline.active.alive));
    renderStages();
  }

  async function refreshLive() {
    // Prefer /api/live after portal restart; fallback to static hot file (no restart)
    let live = null;
    try {
      const r = await fetch("/api/live?" + Date.now());
      if (r.ok) live = await r.json();
    } catch (_) {}
    if (!live) {
      try {
        const r2 = await fetch("/static/live.json?" + Date.now());
        if (r2.ok) live = await r2.json();
      } catch (_) {}
    }
    if (live) {
      pipeline.live = live;
      renderLive(live);
    }
  }

  async function startStage(id) {
    const stage = (pipeline.stages || []).find((s) => s.id === id);
    if (!stage) return;
    const gate = resolveStartGate(stage);
    if (!gate.can) {
      alert(gate.reason || "Старт сейчас недоступен");
      return;
    }
    let payload = {};
    if (stage.danger) {
      const msg =
        id === "full_qlora"
          ? "Запустить ПОЛНЫЙ QLoRA (не smoke)? Это долгий GPU-прогон. Продолжить?"
          : id === "merge"
            ? "Merge LoRA→BF16 (~52 ГБ на диск). Продолжить?"
            : id === "gguf_quant"
              ? "GGUF: text HF → BF16 (~50 ГБ) → Q4_K_M. Долго, нужно свободное место в каталоге проекта. Продолжить?"
              : `Запустить опасную стадию «${stage.title || id}»?`;
      const ok = window.confirm(msg);
      if (!ok) return;
      payload = { confirm: true };
    }
    const r = await fetch(`/api/stages/${id}/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      const t = await r.text();
      alert("Не удалось стартовать: " + t);
      await refreshPipeline();
      return;
    }
    await refreshPipeline();
  }

  btnStop.addEventListener("click", async () => {
    await fetch("/api/stages/stop", { method: "POST" });
    await refreshPipeline();
  });

  function connectSSE() {
    const es = new EventSource("/api/sse");
    es.onopen = () => {
      connEl.textContent = "SSE";
      connEl.classList.add("on");
      connEl.classList.remove("off");
    };
    es.onerror = () => {
      connEl.textContent = "SSE…";
      connEl.classList.remove("on");
      connEl.classList.add("off");
    };
    es.onmessage = (msg) => {
      try {
        const data = JSON.parse(msg.data);
        if (data.type === "snapshot") {
          (data.events || []).forEach(pushLog);
          refreshPipeline();
          refreshLive();
        } else if (data.type === "event" && data.event) {
          const ev = data.event;
          const key = `ev:${ev.id || ""}:${String(ev.message || "").slice(0, 200)}`;
          if (!seenLogKeys.has(key)) {
            rememberLogKey(key);
            pushLog(ev);
          }
          if (ev.status || ev.level === "train" || ev.detail && ev.detail.summary) refreshPipeline();
          pollLogTail();
        } else if (data.type === "ping") {
          refreshLive();
          pollLogTail();
        }
      } catch (_) {}
    };
  }

  async function loadStack() {
    if (!stackList) return;
    const stackMeta = document.getElementById("stackMeta");
    const stackNote = document.getElementById("stackNote");
    try {
      const r = await fetch("/static/stack.json?" + Date.now());
      if (!r.ok) return;
      const data = await r.json();
      const items = data.items || [];
      if (stackMeta) {
        const n = items.length;
        const when = data.generated_at ? ` · ${data.generated_at}` : "";
        const freeze = data.freeze_count != null ? ` · lock ${data.freeze_count}` : "";
        stackMeta.textContent = `${n} pkg${when}${freeze}`;
      }
      if (stackNote) {
        if (data.note) {
          stackNote.hidden = false;
          stackNote.textContent = data.note;
          stackNote.title = data.note;
        } else {
          stackNote.hidden = true;
          stackNote.textContent = "";
          stackNote.removeAttribute("title");
        }
      }
      let lastGroup = null;
      stackList.innerHTML = items
        .map((it) => {
          let html = "";
          const g = it.group || "core";
          if (g !== lastGroup) {
            lastGroup = g;
            const label =
              g === "env" ? "среда" : g === "core" ? "ядро train" : "зависимости";
            html += `<dt class="stack-sep">${esc(label)}</dt><dd class="stack-sep-dd"></dd>`;
          }
          let ver = it.version || "—";
          if (it.name === "torch" && it.cuda) {
            ver = `${ver} · cu${it.cuda}${it.cuda_available ? "" : " (!)" }`;
          }
          html += `<dt title="${esc(g)}">${esc(it.name)}</dt><dd>${esc(ver)}</dd>`;
          return html;
        })
        .join("");
    } catch (_) {}
  }

  refreshPipeline().then(() => {
    connectSSE();
    pollLogTail();
    pollEvents();
  });
  refreshLive();
  loadStack();
  setInterval(refreshPipeline, 4000);
  setInterval(refreshLive, 800);
  setInterval(pollLogTail, 1000);
  setInterval(pollEvents, 2000);
})();

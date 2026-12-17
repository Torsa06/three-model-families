(() => {
  "use strict";

  const executionModeSelect = document.getElementById("execution-mode");
  const runtimeMetaEl = document.getElementById("runtime-meta");
  const runAllBtn = document.getElementById("btn-run-all");
  const runAllStatusEl = document.getElementById("run-all-status");
  const refreshStatusBtn = document.getElementById("btn-refresh-status");

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function getSelectedMode() {
    return executionModeSelect ? executionModeSelect.value : "local";
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const data = await res.json();
      const models = data.models || {};
      Object.entries(models).forEach(([key, info]) => {
        const el = document.getElementById(`status-${key}`);
        if (!el) return;
        el.className = `chip-state state-${info.state}`;
        if (info.state === "loaded") {
          el.textContent = `Loaded on CPU (${info.load_seconds ?? "?"}s)`;
        } else if (info.state === "loading") {
          el.textContent = "Loading...";
        } else if (info.state === "error") {
          el.textContent = "Error (see output)";
        } else {
          el.textContent = "Not loaded yet (lazy)";
        }
      });

      if (runtimeMetaEl) {
        const tokenState = data.hf_token_configured
          ? "HF_API_TOKEN configured in .env (fallback available)"
          : "HF_API_TOKEN not set (local CPU mode)";
        runtimeMetaEl.textContent = `Max cached models in RAM: ${data.max_cached_models} · Default mode: ${data.execution_mode} · ${tokenState}`;
      }
    } catch (_) {
      // Non-fatal status polling error
    }
  }

  async function postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) {
      throw new Error(body.error || `Request failed with HTTP ${res.status}`);
    }
    return body;
  }

  function setSectionBusy(prefix, busy, buttonEl) {
    const loadingEl = document.getElementById(`${prefix}-loading`);
    const errorEl = document.getElementById(`${prefix}-error`);
    if (loadingEl) loadingEl.hidden = !busy;
    if (busy && errorEl) {
      errorEl.hidden = true;
      errorEl.textContent = "";
    }
    if (buttonEl) buttonEl.disabled = busy;
  }

  function showSectionError(prefix, message) {
    const errorEl = document.getElementById(`${prefix}-error`);
    if (errorEl) {
      errorEl.textContent = message;
      errorEl.hidden = false;
    }
  }

  function showSource(prefix, source, latency) {
    const pill = document.getElementById(`${prefix}-source`);
    if (!pill) return;
    pill.textContent = `${source} · ${latency}s`;
    pill.hidden = false;
  }

  function renderBertPredictions(targetId, data) {
    const el = document.getElementById(targetId);
    if (!el) return;
    const rows = (data.predictions || [])
      .map(
        (p) => `
      <tr>
        <td>#${p.rank}</td>
        <td><code>${escapeHtml(p.token)}</code></td>
        <td>
          ${p.probability_pct}% (${p.score.toFixed(4)})
          <div class="prob-bar-wrap"><div class="prob-bar" style="width:${Math.min(100, p.probability_pct)}%"></div></div>
        </td>
        <td>${escapeHtml(p.sequence)}</td>
      </tr>`
      )
      .join("");

    el.innerHTML = `
      <p><strong>Original input:</strong> <code>${escapeHtml(data.input)}</code></p>
      <table class="result-table">
        <thead>
          <tr><th>Rank</th><th>Predicted Token</th><th>Probability</th><th>Completed Sequence</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function renderGpt2Result(data) {
    const el = document.getElementById("gpt2-output");
    if (!el) return;
    const s = data.settings || {};
    el.innerHTML = `
      <p><strong>Input prompt:</strong> <code>${escapeHtml(data.prompt)}</code></p>
      <p><strong>Generated continuation:</strong></p>
      <div class="mono-block">${escapeHtml(data.continuation || "(empty continuation)")}</div>
      <p class="top-spacing"><strong>Full text:</strong></p>
      <div class="mono-block">${escapeHtml(data.full_text)}</div>
      <p class="muted top-spacing">
        <strong>Generation settings:</strong>
        <code>do_sample=${escapeHtml(s.do_sample)}</code>,
        <code>max_new_tokens=${escapeHtml(s.max_new_tokens)}</code>,
        <code>pad_token_id=${escapeHtml(s.pad_token_id)}</code>,
        <code>eos_token_id=${escapeHtml(s.eos_token_id)}</code>
      </p>
    `;
  }

  function renderT5Result(prefix, data) {
    const el = document.getElementById(`${prefix}-output`);
    if (!el) return;
    let flanHtml = "";
    if (data.flan_comparison) {
      const f = data.flan_comparison;
      flanHtml = `
        <div class="note-box top-spacing">
          <strong>Explicit Comparison &mdash; <code>${escapeHtml(f.model_id)}</code></strong>
          (${escapeHtml(f.inference_source)} &middot; ${f.latency_seconds}s):
          <div class="mono-block top-spacing">${escapeHtml(f.output)}</div>
          <p class="muted">${escapeHtml(f.note)}</p>
        </div>
      `;
    }
    el.innerHTML = `
      <p><strong>Original input sent to <code>${escapeHtml(data.model_id)}</code>:</strong></p>
      <div class="mono-block">${escapeHtml(data.input)}</div>
      <p class="top-spacing"><strong>Generated output (<code>${escapeHtml(data.model_id)}</code>):</strong></p>
      <div class="mono-block">${escapeHtml(data.output)}</div>
      <p class="muted top-spacing">${escapeHtml(data.limitations)}</p>
      ${flanHtml}
    `;
  }

  function renderSwapBert(data) {
    const el = document.getElementById("swap-bert-output");
    if (!el) return;
    const rows = (data.predictions || [])
      .map(
        (p) => `
      <tr>
        <td>#${p.rank}</td>
        <td><code>${escapeHtml(p.token)}</code></td>
        <td>${p.probability_pct}%</td>
        <td>${escapeHtml(p.sequence)}</td>
      </tr>`
      )
      .join("");
    el.innerHTML = `
      <p><strong>Prompt with trailing [MASK]:</strong> <code>${escapeHtml(data.input)}</code></p>
      <table class="result-table">
        <thead><tr><th>Rank</th><th>Token</th><th>Prob.</th><th>Result</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p class="note-box top-spacing"><strong>Why this is not open-ended generation:</strong> ${escapeHtml(data.why_unsuitable)}</p>
    `;
  }

  function renderSwapGpt2(data) {
    const el = document.getElementById("swap-gpt2-output");
    if (!el) return;
    el.innerHTML = `
      <p><strong>Full sentence with blank:</strong> <code>${escapeHtml(data.original_sentence)}</code></p>
      <p><strong>Prefix sent to GPT-2:</strong> <code>${escapeHtml(data.prefix_sent_to_gpt2)}</code></p>
      <p><strong>Ignored right-hand context:</strong> <code>${escapeHtml(data.ignored_right_context || "(none)")}</code></p>
      <p><strong>GPT-2 continuation:</strong></p>
      <div class="mono-block">${escapeHtml(data.full_text)}</div>
      <p class="note-box top-spacing"><strong>Why this is not true infilling:</strong> ${escapeHtml(data.why_unsuitable)}</p>
    `;
  }

  async function runSingle(prefix, buttonId, endpoint, payloadBuilder, renderer) {
    const btn = document.getElementById(buttonId);
    setSectionBusy(prefix, true, btn);
    const statusPoller = setInterval(refreshStatus, 1200);
    try {
      const data = await postJson(endpoint, payloadBuilder());
      showSource(prefix, data.inference_source, data.latency_seconds);
      renderer(data);
    } catch (err) {
      showSectionError(prefix, err.message);
    } finally {
      clearInterval(statusPoller);
      setSectionBusy(prefix, false, btn);
      refreshStatus();
    }
  }

  document.getElementById("btn-run-bert")?.addEventListener("click", () =>
    runSingle(
      "bert",
      "btn-run-bert",
      "/api/bert",
      () => ({
        text: document.getElementById("bert-input").value,
        top_k: 5,
        mode: getSelectedMode(),
      }),
      (data) => renderBertPredictions("bert-output", data)
    )
  );

  document.getElementById("btn-run-gpt2")?.addEventListener("click", () =>
    runSingle(
      "gpt2",
      "btn-run-gpt2",
      "/api/gpt2",
      () => ({
        prompt: document.getElementById("gpt2-input").value,
        max_new_tokens: Number(document.getElementById("gpt2-max-tokens").value || 25),
        mode: getSelectedMode(),
      }),
      renderGpt2Result
    )
  );

  document.getElementById("btn-run-t5-trans")?.addEventListener("click", () =>
    runSingle(
      "t5-trans",
      "btn-run-t5-trans",
      "/api/t5",
      () => ({
        task: "translation",
        text: document.getElementById("t5-trans-input").value,
        include_flan_comparison: document.getElementById("t5-compare-flan").checked,
        mode: getSelectedMode(),
      }),
      (data) => renderT5Result("t5-trans", data)
    )
  );

  document.getElementById("btn-run-t5-sum")?.addEventListener("click", () =>
    runSingle(
      "t5-sum",
      "btn-run-t5-sum",
      "/api/t5",
      () => ({
        task: "summarization",
        text: document.getElementById("t5-sum-input").value,
        include_flan_comparison: document.getElementById("t5-compare-flan").checked,
        mode: getSelectedMode(),
      }),
      (data) => renderT5Result("t5-sum", data)
    )
  );

  document.getElementById("btn-run-swap-bert")?.addEventListener("click", () =>
    runSingle(
      "swap-bert",
      "btn-run-swap-bert",
      "/api/swap/bert-continue",
      () => ({
        sentence: document.getElementById("swap-bert-input").value,
        top_k: 5,
        mode: getSelectedMode(),
      }),
      renderSwapBert
    )
  );

  document.getElementById("btn-run-swap-gpt2")?.addEventListener("click", () =>
    runSingle(
      "swap-gpt2",
      "btn-run-swap-gpt2",
      "/api/swap/gpt2-infill",
      () => ({
        sentence: document.getElementById("swap-gpt2-input").value,
        max_new_tokens: 12,
        mode: getSelectedMode(),
      }),
      renderSwapGpt2
    )
  );

  runAllBtn?.addEventListener("click", async () => {
    runAllBtn.disabled = true;
    runAllStatusEl.hidden = false;
    runAllStatusEl.textContent = "Running BERT, GPT-2, and T5 sequentially on CPU to keep memory usage safe...";

    const steps = [
      {
        prefix: "bert",
        btn: "btn-run-bert",
        url: "/api/bert",
        payload: () => ({ text: document.getElementById("bert-input").value, top_k: 5, mode: getSelectedMode() }),
        render: (d) => renderBertPredictions("bert-output", d),
      },
      {
        prefix: "gpt2",
        btn: "btn-run-gpt2",
        url: "/api/gpt2",
        payload: () => ({
          prompt: document.getElementById("gpt2-input").value,
          max_new_tokens: Number(document.getElementById("gpt2-max-tokens").value || 25),
          mode: getSelectedMode(),
        }),
        render: renderGpt2Result,
      },
      {
        prefix: "t5-trans",
        btn: "btn-run-t5-trans",
        url: "/api/t5",
        payload: () => ({
          task: "translation",
          text: document.getElementById("t5-trans-input").value,
          include_flan_comparison: document.getElementById("t5-compare-flan").checked,
          mode: getSelectedMode(),
        }),
        render: (d) => renderT5Result("t5-trans", d),
      },
      {
        prefix: "t5-sum",
        btn: "btn-run-t5-sum",
        url: "/api/t5",
        payload: () => ({
          task: "summarization",
          text: document.getElementById("t5-sum-input").value,
          include_flan_comparison: document.getElementById("t5-compare-flan").checked,
          mode: getSelectedMode(),
        }),
        render: (d) => renderT5Result("t5-sum", d),
      },
    ];

    let failures = 0;
    for (const step of steps) {
      setSectionBusy(step.prefix, true, document.getElementById(step.btn));
      try {
        const data = await postJson(step.url, step.payload());
        showSource(step.prefix, data.inference_source, data.latency_seconds);
        step.render(data);
      } catch (err) {
        failures += 1;
        showSectionError(step.prefix, err.message);
      } finally {
        setSectionBusy(step.prefix, false, document.getElementById(step.btn));
        await refreshStatus();
      }
    }

    runAllStatusEl.textContent =
      failures === 0
        ? "Completed all three main demonstrations (BERT, GPT-2, and both T5 tasks)."
        : `Finished sequential run with ${failures} error(s). Check the highlighted output panel(s).`;
    runAllBtn.disabled = false;
  });

  document.querySelectorAll("[data-reset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-reset");
      const defaultVal = btn.getAttribute("data-default");
      const target = document.getElementById(targetId);
      if (target && defaultVal !== null) {
        target.value = defaultVal;
      }
    });
  });

  refreshStatusBtn?.addEventListener("click", refreshStatus);
  refreshStatus();
})();

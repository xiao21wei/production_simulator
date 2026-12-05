"use strict";

(function () {
  const CHART_FONT_SCALE = 1.8;

  const esc = (v) =>
    String(v ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[ch]);

  const STATE = {
    mode: "reasoning", // "reasoning" | "panorama"
    severityFilter: "all",
    processId: 1,
    eventsByEventId: new Map(),
    eventOrder: [],
    selectedEventId: null,
    boardChart: null,
    testChart: null,
    catalogCache: null,
    healthTimer: null,
  };

  const dom = {
    tab: document.querySelector("#kg-board-tab"),
    view: document.querySelector("#kg-board-view"),
    modeReasoningBtn: document.querySelector("#kg-mode-reasoning"),
    modePanoramaBtn: document.querySelector("#kg-mode-panorama"),
    severityFilter: document.querySelector("#kg-severity-filter"),
    eventSelect: document.querySelector("#kg-event-select"),
    boardSummary: document.querySelector("#kg-board-summary"),
    connectionBadge: document.querySelector("#kg-connection-badge"),
    boardChartEl: document.querySelector("#kg-board-chart"),
    decisionCard: document.querySelector("#kg-decision-card"),
    evidenceSection: document.querySelector("#kg-evidence-section"),
    sopSection: document.querySelector("#kg-sop-section"),
    nodeInspector: document.querySelector("#kg-node-inspector"),
    // 模型测试页
    modelTab: document.querySelector("#kg-model-tab"),
    modelPanel: document.querySelector("#kg-model-panel"),
    testProcessSelect: document.querySelector("#kg-test-process-select"),
    testFaultSelect: document.querySelector("#kg-test-fault-select"),
    testMachineStatus: document.querySelector("#kg-test-machine-status"),
    testPendingCount: document.querySelector("#kg-test-pending-count"),
    testActiveAnomalies: document.querySelector("#kg-test-active-anomalies"),
    testTransferred: document.querySelector("#kg-test-transferred"),
    fillFaultBtn: document.querySelector("#kg-fill-fault-sensors"),
    fillNormalBtn: document.querySelector("#kg-fill-normal-sensors"),
    sensorInputsEl: document.querySelector("#kg-test-sensor-inputs"),
    runTestBtn: document.querySelector("#run-kg-model-test-button"),
    testVisSection: document.querySelector("#kg-model-visualization"),
    testVerdictBadge: document.querySelector("#kg-test-verdict-badge"),
    testGraphChartEl: document.querySelector("#kg-test-graph-chart"),
    testEvidenceCard: document.querySelector("#kg-test-evidence-card"),
    testSopCard: document.querySelector("#kg-test-sop-card"),
  };

  function ensureChart(kind) {
    if (typeof window.echarts === "undefined") {
      return null;
    }
    if (kind === "board") {
      if (!dom.boardChartEl) return null;
      if (!STATE.boardChart) {
        STATE.boardChart = window.echarts.init(dom.boardChartEl);
        STATE.boardChart.on("click", (params) => {
          if (params.dataType === "node" && params.data) {
            renderNodeInspector(params.data);
            if (params.data.case_id && STATE.mode === "panorama") {
              void inspectPanoramaCase(params.data.case_id);
            }
          }
        });
      }
      return STATE.boardChart;
    }
    if (!dom.testGraphChartEl) return null;
    if (!STATE.testChart) {
      STATE.testChart = window.echarts.init(dom.testGraphChartEl);
    }
    return STATE.testChart;
  }

  function applyFeedbackStatusToSubgraph(subgraph, feedbackStatus) {
    if (!subgraph || !Array.isArray(subgraph.nodes)) {
      return subgraph;
    }
    const isRecovered = feedbackStatus === "recovered";
    const clonedNodes = subgraph.nodes.map((node) => {
      if (node.id !== (subgraph.feedback_node_id || "NODE_FEEDBACK_LOOP")) {
        return node;
      }
      return {
        ...node,
        name: isRecovered ? "执行闭环 ✓ 已恢复" : "执行闭环 (处置中)",
        itemStyle: { color: isRecovered ? "#4fe0a4" : "#ffbd59" },
        detail: {
          ...(node.detail || {}),
          feedback_status: feedbackStatus,
        },
      };
    });
    const clonedLinks = (subgraph.links || []).map((lk) => {
      if (lk.target !== (subgraph.feedback_node_id || "NODE_FEEDBACK_LOOP")) {
        return lk;
      }
      return {
        ...lk,
        lineStyle: {
          ...(lk.lineStyle || {}),
          color: isRecovered ? "#4fe0a4" : "#ffbd59",
          type: isRecovered ? "solid" : "dashed",
          width: isRecovered ? 2.4 : 1.6,
        },
      };
    });
    return {
      ...subgraph,
      nodes: clonedNodes,
      links: clonedLinks,
    };
  }

  function renderEChartsGraph(chart, graphData) {
    if (!chart || !graphData || !Array.isArray(graphData.nodes)) {
      return;
    }
    const isReasoning = graphData.mode === "reasoning";
    const nodes = graphData.nodes.map((n) => ({
      ...n,
      draggable: true,
      label: {
        show: true,
        position: isReasoning ? "bottom" : "right",
        color: "#17313d",
        fontSize: (isReasoning ? 11.5 : 10.5) * CHART_FONT_SCALE,
        fontWeight: 700,
        distance: 5,
        backgroundColor: "rgba(255,255,255,0.94)",
        borderRadius: 5,
        padding: [2, 5],
      },
    }));
    const links = (graphData.links || []).map((lk) => ({
      ...lk,
      symbolSize: [4, 9],
      lineStyle: {
        curveness: isReasoning ? 0.08 : 0.12,
        ...(lk.lineStyle || {}),
      },
      label: {
        fontSize: (10 * CHART_FONT_SCALE),
        color: "#355563",
        fontWeight: 600,
        ...(lk.label || {}),
      },
    }));

    chart.setOption(
      {
        backgroundColor: "transparent",
        tooltip: {
          trigger: "item",
          backgroundColor: "rgba(255, 255, 255, 0.98)",
          borderColor: "rgba(8, 127, 140, 0.28)",
          textStyle: {
            color: "#17313d",
            fontSize: (12 * CHART_FONT_SCALE),
            fontWeight: 600,
          },
          formatter: (params) => {
            if (params.dataType === "edge") {
              const lbl = params.data?.label?.formatter || "关联";
              return `${esc(params.data.source)} → ${esc(params.data.target)}<br/>关系：${esc(lbl)}`;
            }
            const d = params.data?.detail || {};
            const lines = [`<strong>${esc(params.data?.name)}</strong>`];
            if (d.type) lines.push(`节点类型：${esc(d.type)}`);
            if (d.case_id) lines.push(`案例：${esc(d.case_id)}`);
            if (d.note) lines.push(`${esc(d.note)}`);
            if (d.description) lines.push(`${esc(d.description)}`);
            return lines.join("<br/>");
          },
        },
        series: [
          {
            type: "graph",
            layout: "none",
            roam: true,
            scaleLimit: { min: 0.35, max: 3.0 },
            edgeSymbol: ["none", "arrow"],
            edgeSymbolSize: [4, 9],
            categories: graphData.categories || [],
            data: nodes,
            links: links,
            emphasis: {
              focus: "adjacency",
              lineStyle: { width: 3.5 },
            },
          },
        ],
      },
      true,
    );
  }

  function renderEvidenceTableHtml(checks, summary) {
    if (!checks || checks.length === 0) {
      return '<div class="kg-empty-drawer">暂无在线传感器物理特征比对。</div>';
    }
    const statusMap = {
      matched: ["matched", "吻合 ✓"],
      mismatch: ["mismatch", "待核 !"],
      unavailable: ["unavailable", "未传"],
    };
    const rows = checks
      .map((chk) => {
        const [cls, label] = statusMap[chk.status] || ["unavailable", "--"];
        const cur = chk.current_value == null ? "--" : `${chk.current_value}${chk.unit || ""}`;
        const ref = chk.reference_value == null ? "--" : `${chk.reference_value}${chk.unit || ""}`;
        return `
          <tr>
            <td>${esc(chk.label)}</td>
            <td>${esc(cur)}</td>
            <td>${esc(ref)}</td>
            <td><span class="kg-ev-tag ${cls}">${label}</span></td>
          </tr>
        `;
      })
      .join("");
    const verdict = summary?.verdict ? `<div style="color:#7e9ba6;margin-bottom:6px">${esc(summary.verdict)}</div>` : "";
    return `
      <h4>物理证据交叉校验</h4>
      ${verdict}
      <table class="kg-evidence-table">
        <thead><tr><th>物理指标</th><th>当前实测</th><th>健康基准</th><th>校验</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function renderSopListHtml(steps) {
    if (!steps || steps.length === 0) {
      return '<div class="kg-empty-drawer">暂无处置 SOP 步骤。</div>';
    }
    const items = steps
      .map(
        (s) => `
          <li class="kg-sop-item">
            <strong>步骤 ${esc(s.step)} · ${esc(s.measure_name)}（${esc(s.action_type)}）</strong>
            <p>${esc(s.description)}</p>
          </li>
        `,
      )
      .join("");
    return `<h4>四步标准化处置 SOP</h4><ul class="kg-sop-list">${items}</ul>`;
  }

  function renderNodeInspector(nodeData) {
    if (!dom.nodeInspector || !nodeData) return;
    const detail = nodeData.detail || {};
    const rows = Object.entries(detail)
      .filter(([k, v]) => v !== null && v !== undefined && typeof v !== "object")
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`)
      .join("");
    dom.nodeInspector.innerHTML = `
      <h4>节点属性 · ${esc(nodeData.name)}</h4>
      <dl class="kg-kv-list">${rows || "<dt>ID</dt><dd>" + esc(nodeData.id) + "</dd>"}</dl>
    `;
    dom.nodeInspector.classList.remove("hidden");
  }

  function renderReasoningDrawer(record) {
    if (!record || !record.kg_reasoning) {
      dom.decisionCard.innerHTML =
        '<div class="kg-empty-drawer">当前工艺尚无自动触发的知识图谱推理记录。可点击“工艺全景图谱”浏览该工艺全部案例与处置预案。</div>';
      dom.evidenceSection.classList.add("hidden");
      dom.sopSection.classList.add("hidden");
      dom.nodeInspector.classList.add("hidden");
      return;
    }

    const r = record.kg_reasoning;
    const d = r.decision;
    const mc = r.matched_case || {};
    const fbStatus = record.feedback_status || "in_progress";
    const fbText = fbStatus === "recovered" ? "已恢复闭环 ✓" : "处置执行中";

    dom.decisionCard.innerHTML = `
      <h4>
        <span>${esc(mc.case_name || r.raw_fault_class)}</span>
        <span class="kg-sev-badge ${esc(d.severity_level)}">${esc(d.severity_level)} ${esc(d.severity_name)}</span>
      </h4>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px">
        <span style="color:#7e9ba6">${esc(mc.case_id || "--")} · 设备 M${esc(r.machine_id)}</span>
        <span class="kg-feedback-pill ${esc(fbStatus)}">${fbText}</span>
      </div>
      <dl class="kg-kv-list">
        <dt>调度指令</dt><dd>${esc(d.anomaly_type_cn)} (${esc(d.anomaly_type)}) · 持续 ${esc(d.recommended_duration)} 步</dd>
        <dt>分级依据</dt><dd>${esc(mc.severity_basis || "--")}</dd>
        <dt>上下文推理</dt><dd>${esc(mc.adjustment_reason || "--")}</dd>
        <dt>根因定位</dt><dd>${esc(mc.root_cause || "--")}</dd>
      </dl>
    `;

    dom.evidenceSection.innerHTML = renderEvidenceTableHtml(r.evidence_checks, r.evidence_summary);
    dom.evidenceSection.classList.remove("hidden");
    dom.sopSection.innerHTML = renderSopListHtml(r.sop_steps);
    dom.sopSection.classList.remove("hidden");
  }

  async function inspectPanoramaCase(caseId) {
    try {
      const resp = await fetch(`/api/kg/case?case_id=${encodeURIComponent(caseId)}`, { cache: "no-store" });
      if (!resp.ok) return;
      const c = await resp.json();
      dom.decisionCard.innerHTML = `
        <h4>
          <span>${esc(c.name)}</span>
          <span class="kg-sev-badge ${esc(c.severity_level)}">${esc(c.severity_level)} ${esc(c.severity_name)}</span>
        </h4>
        <dl class="kg-kv-list">
          <dt>案例编号</dt><dd>${esc(c.case_id)}（故障类 ${esc(c.fault_class)}）</dd>
          <dt>默认调度</dt><dd>${esc(c.anomaly_type_cn)} · ${esc(c.recommended_duration)} 步</dd>
          <dt>分级依据</dt><dd>${esc(c.severity_basis)}</dd>
          <dt>现象摘要</dt><dd>${esc(c.symptom_description)}</dd>
        </dl>
      `;
      const checks = (c.evidence_rules || []).map((rule) => ({
        label: rule.label,
        unit: rule.unit,
        current_value: rule.case_observed_value,
        reference_value: rule.reference_value,
        status: "matched",
      }));
      dom.evidenceSection.innerHTML = renderEvidenceTableHtml(checks, {
        verdict: "案例基准观测指标（左列为该故障典型实测值）",
      });
      dom.evidenceSection.classList.remove("hidden");
      dom.sopSection.innerHTML = renderSopListHtml(c.sop_steps);
      dom.sopSection.classList.remove("hidden");
    } catch (_) {
      // ignore network jitter
    }
  }

  function refreshEventSelectOptions() {
    if (!dom.eventSelect) return;
    const prev = dom.eventSelect.value;
    dom.eventSelect.replaceChildren();
    const list = STATE.eventOrder
      .map((eid) => STATE.eventsByEventId.get(eid))
      .filter((item) => item && Number(item.process_id) === Number(STATE.processId));

    if (list.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "当前工艺暂无推理事件";
      dom.eventSelect.append(opt);
      STATE.selectedEventId = null;
      return;
    }

    for (const item of list) {
      const opt = document.createElement("option");
      opt.value = String(item.event_id);
      const fb = item.feedback_status === "recovered" ? "✓已恢复" : "处置中";
      opt.textContent = `M${item.machine_id} · ${item.severity_level} · ${item.case_name} [${fb}]`;
      dom.eventSelect.append(opt);
    }

    const target = list.some((i) => String(i.event_id) === String(STATE.selectedEventId || prev))
      ? String(STATE.selectedEventId || prev)
      : String(list[0].event_id);
    dom.eventSelect.value = target;
    STATE.selectedEventId = Number(target);
  }

  async function renderBoard() {
    if (!dom.view || dom.view.classList.contains("hidden")) {
      return;
    }
    const chart = ensureChart("board");
    if (!chart) return;
    chart.resize();

    if (STATE.mode === "reasoning") {
      refreshEventSelectOptions();
      const rec = STATE.selectedEventId !== null ? STATE.eventsByEventId.get(Number(STATE.selectedEventId)) : null;
      if (rec && rec.kg_reasoning) {
        dom.boardSummary.textContent = `工艺 ${STATE.processId} · 实时推理事件 #${rec.event_id}`;
        const graph = applyFeedbackStatusToSubgraph(
          rec.kg_reasoning.reasoning_subgraph,
          rec.feedback_status || "in_progress",
        );
        renderEChartsGraph(chart, graph);
        renderReasoningDrawer(rec);
        return;
      }
      // 当前工艺尚无推理事件时自动展示该工艺全景图谱
      await loadAndRenderPanorama(true);
      return;
    }
    await loadAndRenderPanorama(false);
  }

  async function loadAndRenderPanorama(isAutoFallback) {
    const chart = ensureChart("board");
    if (!chart) return;
    try {
      const resp = await fetch(
        `/api/kg/graph?process_id=${STATE.processId}&severity=${encodeURIComponent(STATE.severityFilter)}`,
        { cache: "no-store" },
      );
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const graph = await resp.json();
      setBadge("KG 已连接", "running");
      dom.boardSummary.textContent = isAutoFallback
        ? `工艺 ${graph.process_name} 全景图谱（${graph.case_count} 案例 · 触发异常后自动切换推理链）`
        : `工艺 ${graph.process_name} 全景图谱（${graph.case_count} 案例 / ${graph.nodes.length} 节点）`;
      renderEChartsGraph(chart, graph);
      if (isAutoFallback) {
        renderReasoningDrawer(null);
      }
    } catch (err) {
      setBadge("KG 未连接", "idle");
      dom.boardSummary.textContent = `知识图谱服务暂不可达（${err.message}）`;
    }
  }

  function setBadge(text, cls) {
    if (!dom.connectionBadge) return;
    dom.connectionBadge.textContent = text;
    dom.connectionBadge.className = `status-pill ${cls}`;
  }

  function setMode(mode) {
    STATE.mode = mode === "panorama" ? "panorama" : "reasoning";
    dom.modeReasoningBtn?.classList.toggle("active", STATE.mode === "reasoning");
    dom.modePanoramaBtn?.classList.toggle("active", STATE.mode === "panorama");
    void renderBoard();
  }

  function ingestInjectedEvents(injectedEvents) {
    if (!Array.isArray(injectedEvents)) return;
    let added = false;
    for (const item of injectedEvents) {
      if (!item || !item.kg_reasoning || item.event_id == null) continue;
      const eid = Number(item.event_id);
      const summary = item.kg_summary || {};
      const entry = {
        ...summary,
        event_id: eid,
        process_id: Number(item.process_id || summary.process_id || 1),
        machine_id: Number(item.machine_id),
        recovery_time: item.recovery_time ?? summary.recovery_time,
        feedback_status: summary.feedback_status || "in_progress",
        kg_reasoning: item.kg_reasoning,
      };
      STATE.eventsByEventId.set(eid, entry);
      if (!STATE.eventOrder.includes(eid)) {
        STATE.eventOrder.unshift(eid);
      }
      STATE.selectedEventId = eid;
      added = true;
    }
    if (added && dom.view && !dom.view.classList.contains("hidden")) {
      void renderBoard();
    }
  }

  function syncMachineStates(snapshot) {
    if (!snapshot || STATE.eventsByEventId.size === 0) return;
    const machineMap = new Map();
    for (const ms of snapshot.machine_states || []) {
      machineMap.set(Number(ms.machine_id), ms);
    }
    const currTime = Number(snapshot.current_time || 0);
    let changed = false;
    for (const entry of STATE.eventsByEventId.values()) {
      if (entry.feedback_status === "recovered") continue;
      const ms = machineMap.get(Number(entry.machine_id));
      const recT = Number(entry.recovery_time);
      if (
        ms
        && !ms.anomaly_type
        && !["failed", "repairing", "degraded"].includes(String(ms.machine_status))
        && Number.isFinite(recT)
        && currTime >= recT - 1e-6
      ) {
        entry.feedback_status = "recovered";
        if (Number(entry.event_id) === Number(STATE.selectedEventId)) {
          changed = true;
        }
      }
    }
    if (changed && dom.view && !dom.view.classList.contains("hidden") && STATE.mode === "reasoning") {
      void renderBoard();
    }
  }

  async function openEvent(eventId, processId) {
    const eid = Number(eventId);
    const pid = Number(processId || 1);
    if (!STATE.eventsByEventId.has(eid) && Number.isFinite(eid)) {
      try {
        const resp = await fetch(`/api/kg/event?event_id=${eid}`, { cache: "no-store" });
        if (resp.ok) {
          const rec = await resp.json();
          STATE.eventsByEventId.set(eid, rec);
          if (!STATE.eventOrder.includes(eid)) {
            STATE.eventOrder.unshift(eid);
          }
        }
      } catch (_) {
        // ignore
      }
    }
    STATE.processId = pid;
    STATE.selectedEventId = eid;
    STATE.mode = "reasoning";
    dom.modeReasoningBtn?.classList.add("active");
    dom.modePanoramaBtn?.classList.remove("active");

    if (typeof window.setActiveProcess === "function") {
      window.setActiveProcess(pid);
    }
    if (typeof window.setDashboardTab === "function") {
      window.setDashboardTab("kg-board");
    }
    await renderBoard();
  }

  // ===== 模型测试页：知识图谱推理交互 =====
  async function loadCatalogForTest() {
    if (STATE.catalogCache) return STATE.catalogCache;
    const resp = await fetch("/api/kg/catalog", { cache: "no-store" });
    if (!resp.ok) throw new Error("知识图谱服务不可用，请先启动 kg_service (8081)");
    STATE.catalogCache = await resp.json();
    return STATE.catalogCache;
  }

  function populateFaultSelectForProcess(pid) {
    if (!STATE.catalogCache || !dom.testFaultSelect) return;
    const items = STATE.catalogCache.processes[String(pid)] || [];
    dom.testFaultSelect.replaceChildren();
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.fault_class;
      opt.textContent = `${item.fault_class} · ${item.name} (${item.base_severity})`;
      dom.testFaultSelect.append(opt);
    }
    renderSensorInputsForSelectedFault();
  }

  function currentCatalogItem() {
    if (!STATE.catalogCache || !dom.testProcessSelect || !dom.testFaultSelect) return null;
    const pid = String(dom.testProcessSelect.value || "1");
    const fc = dom.testFaultSelect.value;
    return (STATE.catalogCache.processes[pid] || []).find((x) => x.fault_class === fc) || null;
  }

  function renderSensorInputsForSelectedFault(useReference = false) {
    if (!dom.sensorInputsEl) return;
    const item = currentCatalogItem();
    dom.sensorInputsEl.replaceChildren();
    if (!item) return;
    for (const spec of item.evidence_metric_specs || []) {
      const val = useReference ? spec.reference_value : spec.case_observed_value;
      const box = document.createElement("label");
      box.className = "kg-sensor-field";
      box.innerHTML = `
        <span>${esc(spec.label)}</span>
        <small>基准: ${esc(spec.reference_value)}${esc(spec.unit || "")}</small>
        <input type="number" step="any" data-metric-key="${esc(spec.metric_key)}" value="${val ?? ""}">
      `;
      dom.sensorInputsEl.append(box);
    }
  }

  async function runKGModelTest() {
    if (typeof window.setModelTestStatus === "function") {
      window.setModelTestStatus("推理中...", "running");
    }
    try {
      const pid = Number(dom.testProcessSelect?.value || 1);
      const fc = dom.testFaultSelect?.value || "";
      const sensorSummary = {};
      for (const input of dom.sensorInputsEl?.querySelectorAll("input[data-metric-key]") || []) {
        const v = Number.parseFloat(input.value);
        if (Number.isFinite(v)) {
          sensorSummary[input.dataset.metricKey] = v;
        }
      }
      const reqBody = {
        process_id: pid,
        machine_id: (pid - 1) * 4,
        sim_time: 100.0,
        raw_fault_class: fc,
        active_fault_labels: fc ? [fc] : [],
        confidence: 0.96,
        sensor_summary: sensorSummary,
        context: {
          machine_status: dom.testMachineStatus?.value || "busy",
          pending_count: Number(dom.testPendingCount?.value || 0),
          active_anomalies_in_stage: Number(dom.testActiveAnomalies?.value || 0),
          has_transferred_workpieces: Boolean(dom.testTransferred?.checked),
        },
      };
      const resp = await fetch("/api/kg/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.error || `HTTP ${resp.status}`);

      if (typeof window.renderModelTestSummary === "function") {
        window.renderModelTestSummary([
          { label: "综合严重等级", value: `${payload.decision.severity_level} (${payload.decision.severity_name})` },
          { label: "调度指令", value: `${payload.decision.anomaly_type_cn} (${payload.decision.recommended_duration} 步)` },
          { label: "命中案例", value: payload.matched_case.case_id },
          { label: "物理证据校验", value: `${payload.evidence_summary.matched_count} / ${payload.evidence_summary.checked_count} 吻合` },
        ]);
      }
      if (typeof window.showModelTestResult === "function") {
        window.showModelTestResult(payload);
      }
      if (dom.testVisSection) {
        dom.testVisSection.classList.remove("hidden");
      }
      if (dom.testVerdictBadge) {
        dom.testVerdictBadge.textContent = `${payload.decision.severity_level} · ${payload.matched_case.adjustment_reason}`;
      }
      if (dom.testEvidenceCard) {
        dom.testEvidenceCard.innerHTML = renderEvidenceTableHtml(
          payload.evidence_checks,
          payload.evidence_summary,
        );
      }
      if (dom.testSopCard) {
        dom.testSopCard.innerHTML = renderSopListHtml(payload.sop_steps);
      }
      const chart = ensureChart("test");
      if (chart) {
        chart.resize();
        renderEChartsGraph(chart, payload.reasoning_subgraph);
      }
      if (typeof window.setModelTestStatus === "function") {
        window.setModelTestStatus("推理完成", "done");
      }
    } catch (err) {
      if (typeof window.showModelTestResult === "function") {
        window.showModelTestResult({ success: false, error: err.message });
      }
      if (typeof window.setModelTestStatus === "function") {
        window.setModelTestStatus("推理失败", "failed");
      }
    }
  }

  async function checkKGHealth() {
    try {
      const resp = await fetch("/api/kg/health", { cache: "no-store" });
      const data = await resp.json();
      if (data.status === "ok") {
        setBadge(`KG 在线 (${data.total_cases}案例)`, "running");
      } else {
        setBadge("KG 离线(自动降级)", "idle");
      }
    } catch (_) {
      setBadge("KG 离线", "idle");
    }
  }

  function bindEvents() {
    dom.modeReasoningBtn?.addEventListener("click", () => setMode("reasoning"));
    dom.modePanoramaBtn?.addEventListener("click", () => setMode("panorama"));
    dom.severityFilter?.addEventListener("change", (e) => {
      STATE.severityFilter = e.target.value || "all";
      if (STATE.mode === "panorama") {
        void renderBoard();
      }
    });
    dom.eventSelect?.addEventListener("change", (e) => {
      const val = e.target.value;
      STATE.selectedEventId = val ? Number(val) : null;
      setMode("reasoning");
    });

    dom.testProcessSelect?.addEventListener("change", (e) => {
      populateFaultSelectForProcess(Number(e.target.value || 1));
    });
    dom.testFaultSelect?.addEventListener("change", () => {
      renderSensorInputsForSelectedFault(false);
    });
    dom.fillFaultBtn?.addEventListener("click", () => renderSensorInputsForSelectedFault(false));
    dom.fillNormalBtn?.addEventListener("click", () => renderSensorInputsForSelectedFault(true));
    dom.runTestBtn?.addEventListener("click", () => void runKGModelTest());

    window.addEventListener("resize", () => {
      STATE.boardChart?.resize();
      STATE.testChart?.resize();
    });
  }

  bindEvents();
  void checkKGHealth();

  window.KGPanel = {
    onTabActivated(processId) {
      STATE.processId = Number(processId || 1);
      window.requestAnimationFrame(() => void renderBoard());
    },
    onProcessChanged(processId) {
      STATE.processId = Number(processId || 1);
      STATE.selectedEventId = null;
      if (dom.view && !dom.view.classList.contains("hidden")) {
        void renderBoard();
      }
    },
    onModelTestTabChanged(tab) {
      if (tab !== "kg") {
        dom.testVisSection?.classList.add("hidden");
        return;
      }
      void loadCatalogForTest()
        .then(() => {
          populateFaultSelectForProcess(Number(dom.testProcessSelect?.value || 1));
          STATE.testChart?.resize();
        })
        .catch((err) => {
          if (typeof window.setModelTestStatus === "function") {
            window.setModelTestStatus("KG 不可用", "failed");
          }
          if (typeof window.showModelTestResult === "function") {
            window.showModelTestResult(err.message);
          }
        });
    },
    resetModelTestResult() {
      dom.testVisSection?.classList.add("hidden");
    },
    ingestInjectedEvents,
    syncMachineStates,
    openEvent,
    reset() {
      STATE.eventsByEventId.clear();
      STATE.eventOrder = [];
      STATE.selectedEventId = null;
      refreshEventSelectOptions();
      if (dom.view && !dom.view.classList.contains("hidden")) {
        void renderBoard();
      }
    },
  };
})();

(() => {
  "use strict";

  const PHASE_LABELS = {
    verify: "1.信息核实",
    assess: "2.影响分析",
    coordinate: "3.资源协调",
    decide_release: "4.决策发布",
    feedback: "5.现场反馈(并行)",
  };

  const CATEGORY_LABELS = {
    machine_anomaly: "设备异常",
    material_shortage: "物料短缺",
    order_insert: "动态插单",
    order_cancel: "订单取消",
  };

  const SCENARIO_LABELS = {
    S0_baseline: "S0 无扰动基准一致验证",
    S1_machine_multi: "S1 多设备并发与级联故障",
    S2_degraded_material: "S2 设备退化与物料短缺补货",
    S3_order_dynamic: "S3 急单插入与动态撤单",
    S4_shift_composite: "S4 全班次混合强扰动压力",
  };

  const ACTION_LABELS = {
    no_action: "观察不处置",
    wait: "等待原机恢复",
    migrate_task: "就近工位迁移",
    local_migrate_machine: "局部故障迁机",
    reoptimize_stage: "工艺段重调度",
    dispatch_material: "触发物料补货",
    insert_orders: "接入动态订单",
    cancel_orders: "动态撤单处置",
    obsolete_skip: "设备已恢复(作废跳过)",
  };

  const state = {
    initialized: false,
    suiteInfo: null,
    selectedSuiteIds: new Set(),
    activeJob: null,
    pollTimer: null,
    detailMode: "phases",
    selectedRecordKey: null,
    selectedLiveEpisodeId: null,
    latestControlState: null,
    mainChart: null,
    detailChart: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function fmtNum(val, digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "--";
    }
    return Number(val).toFixed(digits);
  }

  function qs(selector) {
    return document.querySelector(selector);
  }

  function syncToolbarControlMode(mode, timeScale, running) {
    const modeSel = qs("#control-mode-select");
    const scaleWrap = qs("#human-time-scale-wrap");
    const scaleSel = qs("#human-time-scale-select");
    if (modeSel && mode) {
      modeSel.value = mode === "manual" ? "manual" : "closed_loop";
      modeSel.disabled = Boolean(running);
    }
    if (scaleWrap) {
      scaleWrap.classList.toggle("hidden", mode !== "manual");
    }
    if (scaleSel && timeScale !== undefined && timeScale !== null) {
      const strVal = String(Number(timeScale));
      if ([...scaleSel.options].some((opt) => opt.value === strVal)) {
        scaleSel.value = strVal;
      }
      scaleSel.disabled = Boolean(running);
    }
  }

  async function pushControlConfig() {
    const modeSel = qs("#control-mode-select");
    const scaleSel = qs("#human-time-scale-select");
    const mode = modeSel ? modeSel.value : "closed_loop";
    const timeScale = scaleSel ? Number(scaleSel.value) : 1.0;
    syncToolbarControlMode(mode, timeScale, false);
    try {
      const resp = await fetch("/api/control/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          time_scale: timeScale,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
    } catch (error) {
      const banner = qs("#error-banner");
      if (banner) {
        banner.classList.remove("hidden");
        banner.textContent = `切换管控模式失败：${error.message}`;
      }
    }
  }

  function resetLiveTrace() {
    state.selectedLiveEpisodeId = null;
    state.latestControlState = null;
    renderLiveControlTrace(null);
  }

  function syncLiveSnapshot(snapshot) {
    if (!snapshot) return;
    const isRunning = ["preparing", "running", "paused", "reoptimizing", "animating"].includes(
      snapshot.status
    );
    const control = snapshot.control || null;
    const mode = snapshot.control_mode || control?.mode || "closed_loop";
    const ts = control?.human_config?.time_scale;
    syncToolbarControlMode(mode, ts, isRunning);
    state.latestControlState = control;
    const traceView = qs("#control-trace-view");
    if (traceView && !traceView.classList.contains("hidden")) {
      renderLiveControlTrace(control);
    }
  }

  function renderEpisodeCard(ep, selectedId, onClick) {
    const card = el(
      "div",
      "trace-episode-card" + (selectedId === ep.episode_id ? " selected" : "")
    );
    const head = el("div", "trace-ep-head");
    const catLabel = CATEGORY_LABELS[ep.category] || ep.category;
    const machineTag = ep.machine_id !== null && ep.machine_id !== undefined
      ? ` · M${ep.machine_id}`
      : "";
    head.append(
      el(
        "span",
        "trace-ep-title",
        `${ep.episode_id} · ${catLabel} (P${ep.process_id}${machineTag})`
      )
    );

    let badgeClass = "active";
    let badgeText = "处理中";
    if (ep.obsolete_reason) {
      badgeClass = "obsolete";
      badgeText = "已作废";
    } else if (ep.t_apply !== null && ep.t_apply !== undefined) {
      badgeClass = "applied";
      badgeText = ACTION_LABELS[ep.decision_action] || ep.decision_action || "已下发";
    }
    head.append(el("span", `trace-ep-badge ${badgeClass}`, badgeText));
    card.append(head);

    const lag = ep.t_apply !== null && ep.t_apply !== undefined
      ? `响应耗时 ${fmtNum(ep.t_apply - ep.t_occ)}m`
      : "尚未下发指令";
    const extras = [];
    if (ep.escalated) extras.push("升级协同重排");
    if (ep.merged_count > 0) extras.push(`合并同类×${ep.merged_count}`);
    if (ep.obsolete_reason) extras.push(`作废: ${ep.obsolete_reason}`);
    card.append(
      el(
        "div",
        "trace-ep-meta",
        `t_occ=${fmtNum(ep.t_occ, 1)}m → t_apply=${fmtNum(ep.t_apply, 1)}m | ${lag}${
          extras.length ? " · " + extras.join(" · ") : ""
        }`
      )
    );

    const strip = el("div", "trace-phase-strip");
    const phases = ep.phases || {};
    for (const key of ["verify", "assess", "coordinate", "decide_release", "feedback", "auto_rule", "auto_solve"]) {
      const p = phases[key];
      if (!p) continue;
      const waitStr = Number(p.wait || 0) > 0.01 ? ` +等${fmtNum(p.wait, 1)}` : "";
      const label = PHASE_LABELS[key] || key;
      strip.append(
        el(
          "span",
          `trace-phase-chip ${key}`,
          `${label}: ${fmtNum(p.duration, 1)}m${waitStr}`
        )
      );
    }
    card.append(strip);
    if (onClick) {
      card.addEventListener("click", () => onClick(ep));
    }
    return card;
  }

  function renderLiveControlTrace(control) {
    const summaryEl = qs("#control-trace-summary");
    const listEl = qs("#trace-episodes-list");
    const resEl = qs("#trace-resources-list");
    const countBadge = qs("#trace-episode-count");
    if (!summaryEl || !listEl || !resEl) return;

    summaryEl.replaceChildren();
    listEl.replaceChildren();
    resEl.replaceChildren();

    const mode = control?.mode || "closed_loop";
    const summary = control?.summary || {};
    const eps = control?.episodes || [];
    const bookings = control?.calendar_bookings || {};

    if (countBadge) {
      countBadge.textContent = `${eps.length} 条`;
    }

    const stats = [
      {
        label: "当前管控模式",
        val: mode === "manual" ? "传统人工管控 (5阶段)" : "闭环管控 (自动)",
        cls: mode === "manual" ? "manual-badge" : "auto-badge",
      },
      {
        label: "重调度算法",
        val: control?.reoptimization_method || "Greedy",
      },
      {
        label: "处置事件总计",
        val: String(summary.episode_count ?? eps.length),
      },
      {
        label: "平均响应耗时",
        val: `${fmtNum(summary.mean_response_lag ?? 0, 2)} min`,
      },
      {
        label: "累计人工排队等待",
        val: `${fmtNum(summary.total_wait_time ?? 0, 2)} min`,
      },
      {
        label: "计划修订版本号",
        val: `Rev.${control?.plan_revision ?? 0}`,
      },
    ];
    for (const s of stats) {
      const card = el("div", "trace-stat-card");
      card.append(el("span", null, s.label));
      card.append(el("strong", s.cls || null, s.val));
      summaryEl.append(card);
    }

    if (eps.length === 0) {
      listEl.append(
        el(
          "div",
          "empty-state",
          mode === "manual"
            ? "当前暂无突发处置事件，插入异常、急单或撤单后将实时展示 5 阶段人工流程。"
            : "当前运行在闭环管控模式，可切换顶部“人工管控”模式体验 5 阶段人因排队与处置时序。"
        )
      );
    } else {
      for (const ep of [...eps].reverse()) {
        listEl.append(
          renderEpisodeCard(ep, state.selectedLiveEpisodeId, (clicked) => {
            state.selectedLiveEpisodeId = clicked.episode_id;
            renderLiveControlTrace(state.latestControlState);
          })
        );
      }
    }

    const resNames = Object.keys(bookings).sort();
    if (resNames.length === 0) {
      resEl.append(
        el("div", "empty-state", "人工资源日历仅在“人工管控”模式下启用。")
      );
    } else {
      for (const rName of resNames) {
        const ivs = bookings[rName] || [];
        const card = el("div", "resource-cal-card");
        const head = el("div", "resource-cal-head");
        const friendly = rName.startsWith("planner_")
          ? `车间计划员 (${rName})`
          : `工艺协调员 (${rName})`;
        head.append(el("span", null, friendly));
        head.append(el("span", null, `${ivs.length} 次占用`));
        card.append(head);
        const slots = el("div", "resource-cal-slots");
        if (ivs.length === 0) {
          slots.append(el("span", "trace-ep-meta", "当前空闲"));
        } else {
          for (const pair of ivs.slice(-8)) {
            slots.append(
              el(
                "span",
                "resource-slot-pill",
                `${fmtNum(pair[0], 1)}–${fmtNum(pair[1], 1)}m`
              )
            );
          }
        }
        card.append(slots);
        resEl.append(card);
      }
    }
  }

  function renderSuiteChecklist() {
    const box = qs("#cmp-suite-checklist");
    const countEl = qs("#cmp-suite-selected-count");
    if (!box || !state.suiteInfo) return;
    box.replaceChildren();
    const scenarios = state.suiteInfo.scenarios || [];
    for (const sc of scenarios) {
      const label = el("label", "cmp-suite-item");
      const cb = el("input");
      cb.type = "checkbox";
      cb.checked = state.selectedSuiteIds.has(sc.scenario_id);
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedSuiteIds.add(sc.scenario_id);
        else state.selectedSuiteIds.delete(sc.scenario_id);
        updateSuiteCountBadge();
      });
      const text = el(
        "span",
        null,
        `${sc.dataset_id.replace("fjsp.brandimarte.", "")} · ${sc.scenario_type} (T_ref=${fmtNum(sc.T_ref, 0)})`
      );
      label.append(cb, text);
      box.append(label);
    }
    updateSuiteCountBadge(countEl);
  }

  function updateSuiteCountBadge() {
    const countEl = qs("#cmp-suite-selected-count");
    if (!countEl || !state.suiteInfo) return;
    const total = (state.suiteInfo.scenarios || []).length;
    countEl.textContent = `已选 ${state.selectedSuiteIds.size} / ${total} 个场景`;
  }

  function populateSuiteInfo(info) {
    state.suiteInfo = info;
    const methodBadge = qs("#cmp-badge-reopt");
    const sourceBadge = qs("#cmp-badge-source");
    if (methodBadge) {
      methodBadge.textContent = `重调度策略: ${info.config?.reoptimization_method || "Greedy"}`;
    }
    if (sourceBadge && info.config?.human_control?.parameter_source) {
      sourceBadge.textContent = `参数依据: ${info.config.human_control.parameter_source}`;
    }

    const dsSelect = qs("#cmp-dataset-select");
    if (dsSelect) {
      dsSelect.replaceChildren();
      for (const ds of info.datasets || []) {
        const opt = el("option", null, ds.label || ds.name);
        opt.value = ds.id;
        dsSelect.append(opt);
      }
    }

    const scSelect = qs("#cmp-scenario-select");
    if (scSelect) {
      scSelect.replaceChildren();
      for (const st of info.scenario_types || []) {
        const opt = el("option", null, SCENARIO_LABELS[st] || st);
        opt.value = st;
        if (st === "S3_order_dynamic") opt.selected = true;
        scSelect.append(opt);
      }
    }

    const loadSavedBtn = qs("#cmp-load-saved-button");
    if (loadSavedBtn) {
      loadSavedBtn.disabled = !info.has_saved_screening;
    }

    if (state.selectedSuiteIds.size === 0) {
      for (const sc of info.scenarios || []) {
        state.selectedSuiteIds.add(sc.scenario_id);
      }
    }
    renderSuiteChecklist();
  }

  async function loadSuiteInfo() {
    try {
      const resp = await fetch("/api/comparison/suite", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const info = await resp.json();
      populateSuiteInfo(info);
    } catch (error) {
      const progressText = qs("#cmp-progress-text");
      if (progressText) {
        progressText.textContent = `读取测试套件失败：${error.message}`;
      }
    }
  }

  function toggleComparisonInputMode() {
    const modeSel = qs("#cmp-run-mode");
    const mode = modeSel ? modeSel.value : "suite";
    qs("#cmp-suite-box")?.classList.toggle("hidden", mode !== "suite");
    qs("#cmp-single-box")?.classList.toggle("hidden", mode !== "single");
  }

  function stopJobPolling() {
    if (state.pollTimer !== null) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function renderComparisonJob(job) {
    state.activeJob = job;
    const isRunning = job?.status === "running";
    const runBtn = qs("#cmp-run-button");
    const loadBtn = qs("#cmp-load-saved-button");
    if (runBtn) runBtn.disabled = isRunning;
    if (loadBtn) loadBtn.disabled = isRunning || !state.suiteInfo?.has_saved_screening;

    const total = Number(job?.total_steps || 0);
    const done = Number(job?.completed_steps || 0);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    const fill = qs("#cmp-progress-fill");
    const progressText = qs("#cmp-progress-text");
    const statusPill = qs("#cmp-status-pill");
    if (fill) fill.style.width = `${pct}%`;
    if (progressText) {
      progressText.textContent = job?.error
        ? `出错：${job.error}`
        : `${job?.current_label || "就绪"} (${done}/${total})`;
    }
    if (statusPill) {
      const st = job?.status || "idle";
      statusPill.textContent = st === "running"
        ? "评测中"
        : st === "completed"
          ? "已完成"
          : st === "failed"
            ? "失败"
            : "待命";
      statusPill.className = `status-pill ${st === "completed" ? "finished" : st === "running" ? "running" : st === "failed" ? "failed" : "idle"}`;
    }

    const records = job?.records || [];
    const hasExport = records.length > 0 && !isRunning;
    for (const id of ["#cmp-export-json", "#cmp-export-csv", "#cmp-export-md"]) {
      const btn = qs(id);
      if (btn) btn.disabled = !hasExport;
    }

    // Update KPI cards
    const hier = job?.hierarchical_summary || {};
    const meanEta = Number(hier.mean_eta_pct || 0);
    const nonS0 = records.filter((r) => r.scenario_type !== "S0_baseline");
    const avgTH = nonS0.length
      ? nonS0.reduce((a, b) => a + Number(b.T_H || 0), 0) / nonS0.length
      : records.length
        ? records.reduce((a, b) => a + Number(b.T_H || 0), 0) / records.length
        : 0;
    const avgTA = nonS0.length
      ? nonS0.reduce((a, b) => a + Number(b.T_A || 0), 0) / nonS0.length
      : records.length
        ? records.reduce((a, b) => a + Number(b.T_A || 0), 0) / records.length
        : 0;
    const passCount = records.filter((r) => r.audit_passed).length;

    const kpiEta = qs("#cmp-kpi-eta");
    const kpiEtaBadge = qs("#cmp-kpi-eta-badge");
    if (kpiEta) {
      kpiEta.textContent = records.length ? `${fmtNum(meanEta, 2)}%` : "--";
      kpiEta.className = "cmp-kpi-value " + (
        !records.length
          ? ""
          : meanEta >= 25.0
            ? "target-pass"
            : meanEta > 0
              ? "target-warn"
              : "target-fail"
      );
    }
    if (kpiEtaBadge) {
      kpiEtaBadge.textContent = !records.length
        ? "目标 ≥25%"
        : meanEta >= 25.0
          ? "达成 ≥25% 指标"
          : "未达 25% 线";
    }
    if (qs("#cmp-kpi-th")) {
      qs("#cmp-kpi-th").textContent = records.length ? `${fmtNum(avgTH, 1)} m` : "--";
    }
    if (qs("#cmp-kpi-ta")) {
      qs("#cmp-kpi-ta").textContent = records.length ? `${fmtNum(avgTA, 1)} m` : "--";
    }
    if (qs("#cmp-kpi-audit")) {
      qs("#cmp-kpi-audit").textContent = records.length
        ? `${passCount} / ${records.length}`
        : "--";
    }

    renderComparisonTable(records);
    renderMainComparisonChart(records);
    renderDetailComparisonChart(job);
    renderRecordEpisodeDrawer(job);
  }

  function renderComparisonTable(records) {
    const tbody = qs("#cmp-table-body");
    if (!tbody) return;
    tbody.replaceChildren();
    if (!records.length) {
      const tr = el("tr");
      const td = el("td", null, "点击“开始配对评估”或“加载历史筛选结果”查看明细。");
      td.colSpan = 9;
      tr.append(td);
      tbody.append(tr);
      return;
    }

    if (!state.selectedRecordKey || !records.some((r) => r.record_key === state.selectedRecordKey)) {
      const nonS0 = records.find((r) => r.scenario_type !== "S0_baseline");
      state.selectedRecordKey = (nonS0 || records[0]).record_key;
    }

    for (const r of records) {
      const tr = el(
        "tr",
        r.record_key === state.selectedRecordKey ? "selected" : null
      );
      const shortDs = String(r.dataset_id).replace("fjsp.brandimarte.", "");
      tr.append(el("td", null, shortDs));
      tr.append(el("td", null, r.scenario_type));
      tr.append(el("td", null, String(r.replicate_id)));
      tr.append(el("td", null, fmtNum(r.T_ref, 0)));
      tr.append(el("td", null, fmtNum(r.T_H, 2)));
      tr.append(el("td", null, fmtNum(r.T_A, 2)));
      tr.append(el("td", null, fmtNum(r.delta_makespan, 2)));
      const etaCell = el("td", null, `${fmtNum(r.eta_pct, 2)}%`);
      etaCell.style.color = Number(r.eta_pct) >= 25
        ? "#4fe0a4"
        : Number(r.eta_pct) > 0
          ? "#ffbd59"
          : "#ff667d";
      tr.append(etaCell);
      tr.append(
        el(
          "td",
          r.audit_passed ? "cmp-audit-pass" : "cmp-audit-fail",
          r.audit_passed ? "通过" : "异常"
        )
      );
      tr.addEventListener("click", () => {
        state.selectedRecordKey = r.record_key;
        renderComparisonTable(state.activeJob?.records || []);
        renderDetailComparisonChart(state.activeJob);
        renderRecordEpisodeDrawer(state.activeJob);
      });
      tbody.append(tr);
    }
  }

  function renderMainComparisonChart(records) {
    const container = qs("#cmp-main-chart");
    if (!container || typeof window.echarts === "undefined") return;
    if (!state.mainChart) {
      state.mainChart = window.echarts.init(container);
    }
    if (!records.length) {
      state.mainChart.clear();
      return;
    }

    // Aggregate per (dataset, scenario_type) mean for clean readability
    const groups = new Map();
    for (const r of records) {
      const key = `${r.dataset_id.replace("fjsp.brandimarte.", "").split(".")[0]}|${r.scenario_type.replace("_", "\n")}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(r);
    }
    const labels = [...groups.keys()];
    const thVals = [];
    const taVals = [];
    const etaVals = [];
    for (const grp of groups.values()) {
      thVals.push(Number((grp.reduce((s, x) => s + Number(x.T_H), 0) / grp.length).toFixed(2)));
      taVals.push(Number((grp.reduce((s, x) => s + Number(x.T_A), 0) / grp.length).toFixed(2)));
      etaVals.push(Number((grp.reduce((s, x) => s + Number(x.eta_pct), 0) / grp.length).toFixed(2)));
    }

    state.mainChart.setOption(
      {
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        legend: {
          data: ["传统人工 T_H (min)", "闭环管控 T_A (min)", "管控效率提升 η (%)"],
          textStyle: { color: "#e9f4f7", fontSize: 11 },
          top: 4,
        },
        grid: { left: 56, right: 56, top: 44, bottom: 68 },
        xAxis: {
          type: "category",
          data: labels,
          axisLabel: { color: "#9bb8c3", fontSize: 10, interval: 0, rotate: labels.length > 8 ? 25 : 0 },
          axisLine: { lineStyle: { color: "#345668" } },
        },
        yAxis: [
          {
            type: "value",
            name: "完工时间 (min)",
            nameTextStyle: { color: "#9bb8c3", fontSize: 11 },
            axisLabel: { color: "#9bb8c3" },
            splitLine: { lineStyle: { color: "rgba(120,178,194,0.12)" } },
          },
          {
            type: "value",
            name: "提升率 η (%)",
            nameTextStyle: { color: "#4fe0a4", fontSize: 11 },
            axisLabel: { color: "#4fe0a4", formatter: "{value}%" },
            splitLine: { show: false },
          },
        ],
        series: [
          {
            name: "传统人工 T_H (min)",
            type: "bar",
            data: thVals,
            itemStyle: { color: "#ffbd59", borderRadius: [4, 4, 0, 0] },
          },
          {
            name: "闭环管控 T_A (min)",
            type: "bar",
            data: taVals,
            itemStyle: { color: "#30d8d2", borderRadius: [4, 4, 0, 0] },
          },
          {
            name: "管控效率提升 η (%)",
            type: "line",
            yAxisIndex: 1,
            data: etaVals,
            smooth: true,
            symbolSize: 7,
            itemStyle: { color: "#4fe0a4" },
            lineStyle: { width: 2.5 },
            markLine: {
              symbol: "none",
              label: { formatter: "目标 ≥25%", color: "#4fe0a4" },
              lineStyle: { color: "#4fe0a4", type: "dashed", width: 1.5 },
              data: [{ yAxis: 25 }],
            },
          },
        ],
      },
      true
    );
  }

  function renderDetailComparisonChart(job) {
    const container = qs("#cmp-detail-chart");
    if (!container || typeof window.echarts === "undefined") return;
    if (!state.detailChart) {
      state.detailChart = window.echarts.init(container);
    }
    if (!job || !(job.records || []).length) {
      state.detailChart.clear();
      return;
    }

    if (state.detailMode === "sensitivity") {
      const sens = job.sensitivity || [];
      if (!sens.length) {
        state.detailChart.clear();
        state.detailChart.setOption({
          title: {
            text: "未勾选敏感性分析（请勾选或加载历史全量结果查看）",
            left: "center",
            top: "middle",
            textStyle: { color: "#7e9ba6", fontSize: 13 },
          },
        }, true);
        return;
      }
      const byTs = new Map();
      for (const r of sens) {
        const ts = Number(r.time_scale);
        if (!byTs.has(ts)) byTs.set(ts, []);
        byTs.get(ts).push(Number(r.eta_pct));
      }
      const xVals = [...byTs.keys()].sort((a, b) => a - b);
      const yVals = xVals.map((ts) => {
        const arr = byTs.get(ts);
        return Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2));
      });
      state.detailChart.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        grid: { left: 54, right: 24, top: 36, bottom: 44 },
        xAxis: {
          type: "category",
          name: "人工响应时间倍率 (time_scale)",
          nameLocation: "middle",
          nameGap: 26,
          data: xVals.map((x) => `${x.toFixed(1)}x`),
          axisLabel: { color: "#9bb8c3" },
        },
        yAxis: {
          type: "value",
          name: "平均 η (%)",
          axisLabel: { color: "#9bb8c3", formatter: "{value}%" },
          splitLine: { lineStyle: { color: "rgba(120,178,194,0.12)" } },
        },
        series: [{
          name: "平均效率提升 η",
          type: "line",
          data: yVals,
          symbolSize: 8,
          itemStyle: { color: "#30d8d2" },
          areaStyle: { color: "rgba(48,216,210,0.14)" },
          markLine: {
            symbol: "none",
            lineStyle: { color: "#4fe0a4", type: "dashed" },
            data: [{ yAxis: 25 }],
          },
        }],
      }, true);
      return;
    }

    if (state.detailMode === "ablation") {
      const abl = job.ablation || [];
      if (!abl.length) {
        state.detailChart.clear();
        state.detailChart.setOption({
          title: {
            text: "未勾选 2×2 消融实验（请勾选或加载历史全量结果查看）",
            left: "center",
            top: "middle",
            textStyle: { color: "#7e9ba6", fontSize: 13 },
          },
        }, true);
        return;
      }
      const xLabels = abl.map((row) =>
        `${String(row.dataset_id).replace("fjsp.brandimarte.", "").split(".")[0]}/${row.scenario_type.split("_")[0]}`
      );
      state.detailChart.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        legend: {
          data: ["M1 人工标准", "M2 人工+同算法", "A1 自动+局部规则", "A2 全流程闭环"],
          textStyle: { color: "#e9f4f7", fontSize: 11 },
          top: 4,
        },
        grid: { left: 56, right: 20, top: 44, bottom: 48 },
        xAxis: {
          type: "category",
          data: xLabels,
          axisLabel: { color: "#9bb8c3", fontSize: 10 },
        },
        yAxis: {
          type: "value",
          name: "完工时间 (min)",
          axisLabel: { color: "#9bb8c3" },
          splitLine: { lineStyle: { color: "rgba(120,178,194,0.12)" } },
        },
        series: [
          { name: "M1 人工标准", type: "bar", data: abl.map((r) => Number(r.T_M1).toFixed(1)), itemStyle: { color: "#ffbd59" } },
          { name: "M2 人工+同算法", type: "bar", data: abl.map((r) => Number(r.T_M2).toFixed(1)), itemStyle: { color: "#ff667d" } },
          { name: "A1 自动+局部规则", type: "bar", data: abl.map((r) => Number(r.T_A1).toFixed(1)), itemStyle: { color: "#4a9fff" } },
          { name: "A2 全流程闭环", type: "bar", data: abl.map((r) => Number(r.T_A2).toFixed(1)), itemStyle: { color: "#4fe0a4" } },
        ],
      }, true);
      return;
    }

    // Default mode: "phases" breakdown on selected record
    const rec = (job.records || []).find((r) => r.record_key === state.selectedRecordKey)
      || job.records[0];
    const mSum = rec?.manual_summary || job.episodes_by_record?.[rec?.record_key]?.manual_summary;
    const pm = mSum?.phase_mean_durations;
    if (!pm) {
      state.detailChart.clear();
      state.detailChart.setOption({
        title: {
          text: "该记录为历史批量汇总结算，请运行单组/套件对比以查看逐阶段耗时。",
          left: "center",
          top: "middle",
          textStyle: { color: "#7e9ba6", fontSize: 12 },
        },
      }, true);
      return;
    }
    const keys = ["verify", "assess", "coordinate", "decide_release", "feedback", "wait"];
    const names = ["1.核实", "2.分析", "3.协调", "4.决策发布", "5.反馈(并行)", "资源排队等"];
    state.detailChart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { left: 56, right: 20, top: 36, bottom: 44 },
      xAxis: {
        type: "category",
        data: names,
        axisLabel: { color: "#9bb8c3", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        name: "单次事件平均耗时 (min)",
        axisLabel: { color: "#9bb8c3" },
        splitLine: { lineStyle: { color: "rgba(120,178,194,0.12)" } },
      },
      series: [{
        name: "耗时 (min)",
        type: "bar",
        barWidth: "46%",
        data: keys.map((k) => Number((pm[k] || 0).toFixed(2))),
        itemStyle: {
          color: (params) => ["#4a9fff", "#b497ff", "#ffbd59", "#30d8d2", "#4fe0a4", "#ff667d"][params.dataIndex] || "#30d8d2",
          borderRadius: [4, 4, 0, 0],
        },
      }],
    }, true);
  }

  function renderRecordEpisodeDrawer(job) {
    const drawer = qs("#cmp-episode-drawer");
    if (!drawer) return;
    drawer.replaceChildren();
    if (!job || !state.selectedRecordKey) {
      drawer.append(el("div", "empty-state", "选中左侧表格某一行，可核对人工 vs 闭环逐事件响应时序。"));
      return;
    }
    const detail = job.episodes_by_record?.[state.selectedRecordKey];
    if (!detail) {
      drawer.append(
        el("div", "empty-state", "当前选中记录不含逐事件详情（可直接运行单场景或标准套件获取逐事件明细）。")
      );
      return;
    }
    const mEps = detail.manual_episodes || [];
    const aEps = detail.auto_episodes || [];
    const head = el(
      "div",
      "trace-ep-meta",
      `人工管控 ${mEps.length} 次响应 · 闭环管控 ${aEps.length} 次响应`
    );
    drawer.append(head);
    for (const ep of mEps) {
      drawer.append(renderEpisodeCard(ep, null, null));
    }
  }

  async function pollComparisonJob(jobId) {
    stopJobPolling();
    try {
      const resp = await fetch(
        `/api/comparison/status?job_id=${encodeURIComponent(jobId)}`,
        { cache: "no-store" }
      );
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const job = await resp.json();
      renderComparisonJob(job);
      if (job.status === "running") {
        state.pollTimer = window.setTimeout(() => void pollComparisonJob(jobId), 350);
      }
    } catch (error) {
      const progressText = qs("#cmp-progress-text");
      if (progressText) progressText.textContent = `状态查询失败：${error.message}`;
    }
  }

  async function startComparisonRun() {
    const mode = qs("#cmp-run-mode")?.value || "suite";
    const timeScale = Number(qs("#cmp-time-scale")?.value || 1.0);
    const replicates = Number(qs("#cmp-replicates")?.value || 1);
    const deterministic = qs("#cmp-sampling-mode")?.value === "deterministic";
    const includeSens = Boolean(qs("#cmp-opt-sensitivity")?.checked);
    const includeAbl = Boolean(qs("#cmp-opt-ablation")?.checked);

    const payload = {
      mode,
      time_scale: timeScale,
      replicates,
      deterministic,
      include_sensitivity: includeSens,
      include_ablation: includeAbl,
    };
    if (mode === "suite") {
      payload.scenario_ids = [...state.selectedSuiteIds];
    } else {
      payload.dataset_id = qs("#cmp-dataset-select")?.value || "";
      payload.scenario_type = qs("#cmp-scenario-select")?.value || "S3_order_dynamic";
      payload.seed = Number(qs("#cmp-seed-input")?.value || 42);
    }

    try {
      const resp = await fetch("/api/comparison/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await resp.json();
      if (!resp.ok || !result.success) {
        throw new Error(result.error || `HTTP ${resp.status}`);
      }
      renderComparisonJob(result.job);
      void pollComparisonJob(result.job.job_id);
    } catch (error) {
      const progressText = qs("#cmp-progress-text");
      if (progressText) progressText.textContent = `启动失败：${error.message}`;
    }
  }

  async function loadSavedScreening() {
    stopJobPolling();
    try {
      const resp = await fetch("/api/comparison/saved-screening", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      renderComparisonJob(data);
    } catch (error) {
      const progressText = qs("#cmp-progress-text");
      if (progressText) progressText.textContent = `加载历史结果失败：${error.message}`;
    }
  }

  function exportReport(fmt) {
    const jobId = state.activeJob?.job_id;
    if (!jobId) return;
    const url = `/api/comparison/export?job_id=${encodeURIComponent(jobId)}&format=${encodeURIComponent(fmt)}`;
    const link = document.createElement("a");
    link.href = url;
    link.download = "";
    document.body.append(link);
    link.click();
    link.remove();
  }

  function resizeCharts() {
    state.mainChart?.resize?.();
    state.detailChart?.resize?.();
  }

  function onTraceTabActivated() {
    renderLiveControlTrace(state.latestControlState);
  }

  async function onPageActivated() {
    if (!state.suiteInfo) {
      await loadSuiteInfo();
    }
    if (!state.activeJob) {
      try {
        const resp = await fetch("/api/comparison/status", { cache: "no-store" });
        if (resp.ok) {
          const job = await resp.json();
          if (job?.job_id) {
            renderComparisonJob(job);
            if (job.status === "running") {
              void pollComparisonJob(job.job_id);
            }
          }
        }
      } catch (_err) {
        // ignore idle fetch
      }
    }
    window.requestAnimationFrame(resizeCharts);
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    qs("#control-mode-select")?.addEventListener("change", () => void pushControlConfig());
    qs("#human-time-scale-select")?.addEventListener("change", () => void pushControlConfig());

    qs("#cmp-run-mode")?.addEventListener("change", toggleComparisonInputMode);
    qs("#cmp-suite-select-all")?.addEventListener("click", () => {
      for (const sc of state.suiteInfo?.scenarios || []) {
        state.selectedSuiteIds.add(sc.scenario_id);
      }
      renderSuiteChecklist();
    });
    qs("#cmp-suite-clear")?.addEventListener("click", () => {
      state.selectedSuiteIds.clear();
      renderSuiteChecklist();
    });
    qs("#cmp-run-button")?.addEventListener("click", () => void startComparisonRun());
    qs("#cmp-load-saved-button")?.addEventListener("click", () => void loadSavedScreening());
    qs("#cmp-export-json")?.addEventListener("click", () => exportReport("json"));
    qs("#cmp-export-csv")?.addEventListener("click", () => exportReport("csv"));
    qs("#cmp-export-md")?.addEventListener("click", () => exportReport("md"));

    for (const btn of document.querySelectorAll(".cmp-subtab-btn")) {
      btn.addEventListener("click", () => {
        state.detailMode = btn.dataset.mode || "phases";
        for (const b of document.querySelectorAll(".cmp-subtab-btn")) {
          b.classList.toggle("active", b === btn);
        }
        renderDetailComparisonChart(state.activeJob);
      });
    }

    void fetch("/api/control/config", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg) => {
        if (cfg) {
          syncToolbarControlMode(
            cfg.mode || "closed_loop",
            cfg.human_control?.time_scale ?? 1.0,
            false
          );
        }
      })
      .catch(() => {});
  }

  window.ControlComparison = {
    init,
    resetLiveTrace,
    syncLiveSnapshot,
    onTraceTabActivated,
    onPageActivated,
    resizeCharts,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

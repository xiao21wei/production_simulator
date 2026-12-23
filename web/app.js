const UI_FONT_SCALE = 1.25;
const CHART_FONT_SCALE = 1.5;
const MODEL_TEST_CHART_FONT_SCALE = 1.8;
const HLS_MODEL_TEST_FIXED_SEED = 42;
const LNS_MODEL_TEST_FIXED_SEED = 42;

const STATUS_TEXT = {
  idle: "等待启动",
  preparing: "准备数据",
  running: "运行中",
  paused: "已暂停",
  reoptimizing: "重调度中 · 已暂停",
  animating: "队列调整动画 · 已暂停",
  stopping: "正在停止",
  stopped: "已停止",
  finished: "已完成",
  failed: "运行失败",
};

const MACHINE_ANOMALY_BADGE_TEXT = {
  short_failure: "短故障",
  medium_failure: "中故障",
  long_failure: "长故障",
  degraded: "降额",
};

const MACHINE_ANOMALY_INSERT_SOURCE_TEXT = {
  manual: "手动插入",
  auto: "自动插入",
  detection: "模型检测",
};

const DISPOSAL_METHOD_TEXT = {
  no_action: "不处置/观察",
  wait: "工序等待原机恢复",
  migrate: "工序迁移到替代机器",
  reoptimize: "触发重调度",
  degraded_continue: "设备降频继续加工，加工时间延长",
};

const HLS_TEST_METHOD_OPTIONS = [
  ["hls", "HLS"],
  ["nsga2", "NSGA2"],
  ["drl", "DRL"],
  ["hcpga", "HCPGA"],
  ["FIFO_EET", "FIFO_EET"],
  ["FIFO_SPT", "FIFO_SPT"],
  ["MOPNR_EET", "MOPNR_EET"],
  ["MOPNR_SPT", "MOPNR_SPT"],
  ["MWKR_EET", "MWKR_EET"],
  ["MWKR_SPT", "MWKR_SPT"],
];

const LNS_TEST_METHOD_OPTIONS = [
  ["lns", "LNS"],
  ["nco", "NCO"],
  ["nsga2", "NSGA2"],
  ["nsga3", "NSGA3"],
];

const IAC_TEST_METHOD_OPTIONS = [
  ["InfluenceAwareConstruct", "IAC"],
  ["FIFO_SPT", "FIFO_SPT"],
  ["FIFO_EET", "FIFO_EET"],
  ["MOPNR_SPT", "MOPNR_SPT"],
  ["MOPNR_EET", "MOPNR_EET"],
  ["MWKR_SPT", "MWKR_SPT"],
  ["MWKR_EET", "MWKR_EET"],
];

const OUR_MODEL_TEST_METHOD_KEYS = new Set([
  "iac",
  "influenceawareconstruct",
  "hls",
  "lns",
  "drl-lns",
  "drl_lns",
]);
const OUR_MODEL_TEST_METHOD_BADGE = "自研方法";

const MODEL_METHOD_YEARS = {
  ConvTimeNet: 2025,
  HDTCNet: 2025,
  ConvTran: 2023,
  TabM: 2025,
  Trompt: 2023,
  FreConvNet: 2025,
  PRISM: 2026,
};

const MODEL_TEST_METHOD_YEARS = {
  drl: 2023,
  hcpga: 2025,
  nco: 2026,
};

function modelMethodDisplayName(name) {
  const normalized = String(name || "").trim();
  if (!normalized) {
    return normalized;
  }
  const bareName = normalized.replace(
    /\s*[（(]\s*(?:19|20)\d{2}\s*[）)]\s*$/,
    "",
  );
  const year = MODEL_METHOD_YEARS[bareName];
  return year ? `${bareName}（${year}）` : bareName;
}

const EVENT_TEXT = {
  OperationStartEvent: "工序开始",
  OperationFinishEvent: "工序完成",
  TransportFinishEvent: "运输完成",
  ProcessStageBatchScheduleEvent: "工艺批量排程",
  JobSubmitEvent: "作业提交",
  JobStartEvent: "作业开始",
  JobFinishEvent: "作业完成",
  ScheduleEvent: "生成排程",
  OrderInsertEvent: "插单",
  OrderCancelEvent: "订单取消",
  MachineAnomalyEvent: "设备异常",
  MachineRecoveryEvent: "设备恢复",
  MaterialReplenishmentEvent: "物料异常 · 补料",
  MaterialRecoveryEvent: "物料异常 · 恢复",
};

const ANOMALY_LIST_EVENT_TYPES = new Set([
  "OrderInsertEvent",
  "OrderCancelEvent",
  "MachineAnomalyEvent",
  "MachineRecoveryEvent",
  "MaterialReplenishmentEvent",
  "MaterialRecoveryEvent",
]);

const MATERIAL_ANOMALY_EVENT_TYPES = new Set([
  "MaterialReplenishmentEvent",
  "MaterialRecoveryEvent",
]);

const TIMELINE_REBUILD_EVENT_TYPES = new Set([
  "MachineAnomalyEvent",
  "MachineRecoveryEvent",
]);

const JOB_STATUS_TEXT = {
  processing: "加工中",
  completed: "已完成",
  canceled: "已取消",
};

const JOB_OPERATION_STATUS_TEXT = {
  pending: "待排程",
  scheduled: "已排程",
  processing: "加工中",
  completed: "已完成",
  canceled: "已取消",
};

const JOB_DETAIL_REFRESH_MS = 1000;

const PROCESS_ACTIVE_STATUS_TEXT = {
  1: "冲压中",
  2: "焊装中",
  3: "涂装中",
  4: "总装中",
};

const JOB_GROUPS = [
  {
    key: "stage-1",
    status: "processing",
    stage: 1,
    label: "冲压中",
    className: "processing",
  },
  {
    key: "stage-2",
    status: "processing",
    stage: 2,
    label: "焊装中",
    className: "processing",
  },
  {
    key: "stage-3",
    status: "processing",
    stage: 3,
    label: "涂装中",
    className: "processing",
  },
  {
    key: "stage-4",
    status: "processing",
    stage: 4,
    label: "总装中",
    className: "processing",
  },
  {
    key: "completed",
    status: "completed",
    label: "已完成",
    className: "completed",
  },
  {
    key: "canceled",
    status: "canceled",
    label: "已取消",
    className: "canceled",
  },
];

const TIMELINE_OPERATION_STATUSES = new Set([
  "processing",
  "completed",
]);

const DEFAULT_JOB_GROUP_OPEN = {
  "stage-1": false,
  "stage-2": false,
  "stage-3": false,
  "stage-4": false,
  completed: false,
  canceled: false,
};

const ORDER_SOURCE_TEXT = {
  initial: "初始订单",
  auto: "自动插单",
  manual: "手动插单",
};

const ORDER_STATUS_TEXT = {
  processing: "进行中",
  completed: "已完成",
  canceled: "已取消",
  mixed: "部分完成",
};

const elements = {
  anomalyCount: document.querySelector("#anomaly-count"),
  anomalyDialog: document.querySelector("#anomaly-dialog"),
  anomalyDialogClose: document.querySelector("#anomaly-dialog-close"),
  anomalyDialogDismiss: document.querySelector("#anomaly-dialog-dismiss"),
  anomalyList: document.querySelector("#anomaly-list"),
  anomalyMachineSelect: document.querySelector("#anomaly-machine-select"),
  anomalyProcessSelect: document.querySelector("#anomaly-process-select"),
  autoMachineAnomaly: document.querySelector("#auto-machine-anomaly"),
  autoJobSubmit: document.querySelector("#auto-job-submit"),
  cancelDialogClose: document.querySelector("#cancel-dialog-close"),
  cancelDialogDismiss: document.querySelector("#cancel-dialog-dismiss"),
  cancelJobOptions: document.querySelector("#cancel-job-options"),
  cancelOrderOptions: document.querySelector("#cancel-order-options"),
  cancelJobsButton: document.querySelector("#cancel-jobs-button"),
  cancelJobsDialog: document.querySelector("#cancel-jobs-dialog"),
  cancelSelectionCount: document.querySelector("#cancel-selection-count"),
  cancelSelectAll: document.querySelector("#cancel-select-all"),
  clockReadout: document.querySelector("#clock-readout"),
  confirmCancelJobs: document.querySelector("#confirm-cancel-jobs"),
  connectionStatus: document.querySelector("#connection-status"),
  currentTime: document.querySelector("#current-time"),
  datasetSelect: document.querySelector("#dataset-select"),
  deliveryPenalty: document.querySelector("#delivery-penalty"),
  displaySelect: document.querySelector("#display-select"),
  errorBanner: document.querySelector("#error-banner"),
  confirmAnomaly: document.querySelector("#confirm-anomaly"),
  finishedJobs: document.querySelector("#finished-jobs"),
  globalOperationControls: document.querySelector(
    "#global-operation-controls"
  ),
  jobCount: document.querySelector("#job-count"),
  jobDetailBody: document.querySelector("#job-detail-body"),
  jobDetailCaption: document.querySelector("#job-detail-caption"),
  jobDetailPanel: document.querySelector("#job-detail-panel"),
  jobDetailToggle: document.querySelector("#job-detail-toggle"),
  jobPanel: document.querySelector(".job-panel"),
  jobList: document.querySelector("#job-list"),
  jobListPanel: document.querySelector("#job-list-panel"),
  jobListToggle: document.querySelector("#job-list-toggle"),
  insertAnomalyButton: document.querySelector("#insert-anomaly-button"),
  machineBoardSummary: document.querySelector("#machine-board-summary"),
  machineBoardTab: document.querySelector("#machine-board-tab"),
  machineBoardView: document.querySelector("#machine-board-view"),
  machineCardGrid: document.querySelector("#machine-card-grid"),
  materialBoardGrid: document.querySelector("#material-board-grid"),
  materialBoardSummary: document.querySelector("#material-board-summary"),
  materialBoardTab: document.querySelector("#material-board-tab"),
  materialBoardView: document.querySelector("#material-board-view"),
  kgBoardTab: document.querySelector("#kg-board-tab"),
  kgBoardView: document.querySelector("#kg-board-view"),
  kgModelTab: document.querySelector("#kg-model-tab"),
  kgModelPanel: document.querySelector("#kg-model-panel"),
  anomalyModelTab: document.querySelector("#anomaly-model-tab"),
  anomalyModelPanel: document.querySelector("#anomaly-model-panel"),
  anomalyContractHorizon: document.querySelector(
    "#anomaly-contract-horizon"
  ),
  anomalyContractSample: document.querySelector(
    "#anomaly-contract-sample"
  ),
  anomalyContractShape: document.querySelector(
    "#anomaly-contract-shape"
  ),
  anomalyContractStride: document.querySelector(
    "#anomaly-contract-stride"
  ),
  anomalyContractThreshold: document.querySelector(
    "#anomaly-contract-threshold"
  ),
  anomalyContractWindow: document.querySelector(
    "#anomaly-contract-window"
  ),
  anomalyEventTable: document.querySelector("#anomaly-event-table"),
  anomalyEventTimeline: document.querySelector(
    "#anomaly-event-timeline"
  ),
  anomalyEvidenceNote: document.querySelector("#anomaly-evidence-note"),
  anomalyFeatureStrip: document.querySelector("#anomaly-feature-strip"),
  anomalyFutureLabels: document.querySelector("#anomaly-future-labels"),
  anomalyFutureSummary: document.querySelector("#anomaly-future-summary"),
  anomalyKpiGrid: document.querySelector("#anomaly-kpi-grid"),
  anomalyKeySignalsChart: document.querySelector(
    "#anomaly-key-signals-chart"
  ),
  anomalyResultContext: document.querySelector("#anomaly-result-context"),
  anomalyTestModelArtifact: document.querySelector(
    "#anomaly-test-model-artifact"
  ),
  anomalyTestModelName: document.querySelector(
    "#anomaly-test-model-name"
  ),
  anomalyTestMachineSelect: document.querySelector(
    "#anomaly-test-machine-select"
  ),
  anomalyTestTimeHint: document.querySelector("#anomaly-test-time-hint"),
  anomalyTestVisualization: document.querySelector(
    "#anomaly-test-visualization"
  ),
  anomalyTestDatasetSelect: document.querySelector(
    "#anomaly-test-dataset-select"
  ),
  anomalyTestTime: document.querySelector("#anomaly-test-time"),
  anomalyWindowHeatmap: document.querySelector(
    "#anomaly-window-heatmap"
  ),
  anomalyWindowShape: document.querySelector("#anomaly-window-shape"),
  constructionModelTab: document.querySelector("#construction-model-tab"),
  constructionModelPanel: document.querySelector(
    "#construction-model-panel"
  ),
  constructionDatasetOptions: document.querySelector(
    "#construction-test-dataset-options"
  ),
  constructionMethodOptions: document.querySelector(
    "#construction-test-method-options"
  ),
  hlsModelTab: document.querySelector("#hls-model-tab"),
  hlsModelPanel: document.querySelector("#hls-model-panel"),
  hlsGanttChart: document.querySelector("#hls-gantt-chart"),
  hlsGanttSection: document.querySelector("#hls-gantt-section"),
  hlsGanttTooltip: document.querySelector("#hls-gantt-tooltip"),
  hlsTestDatasetOptions: document.querySelector(
    "#hls-test-dataset-options"
  ),
  hlsTestMethodOptions: document.querySelector(
    "#hls-test-method-options"
  ),
  hlsTestMaxIter: document.querySelector("#hls-test-max-iter"),
  hlsTestMaxRepeat: document.querySelector("#hls-test-max-repeat"),
  hlsTestPopulation: document.querySelector("#hls-test-population"),
  hlsTestRandomStrategy: document.querySelector(
    "#hls-test-random-strategy"
  ),
  hlsTestSearchMode: document.querySelector("#hls-test-search-mode"),
  hlsTestSeed: document.querySelector("#hls-test-seed"),
  hlsTestTabuLength: document.querySelector("#hls-test-tabu-length"),
  hlsTestTime: document.querySelector("#hls-test-time"),
  lnsModelPanel: document.querySelector("#lns-model-panel"),
  lnsModelTab: document.querySelector("#lns-model-tab"),
  lnsTestDatasetOptions: document.querySelector(
    "#lns-test-dataset-options"
  ),
  lnsTestMethodOptions: document.querySelector(
    "#lns-test-method-options"
  ),
  lnsTestMaxIters: document.querySelector("#lns-test-max-iters"),
  lnsTestSeed: document.querySelector("#lns-test-seed"),
  lnsTestTime: document.querySelector("#lns-test-time"),
  localInferenceAccuracyChart: document.querySelector(
    "#local-inference-accuracy-chart"
  ),
  localInferenceChartTitle: document.querySelector(
    "#local-inference-chart-title"
  ),
  localInferenceVisualization: document.querySelector(
    "#local-inference-visualization"
  ),
  modelTestOutput: document.querySelector("#model-test-output"),
  modelTestPage: document.querySelector("#model-test-page"),
  modelTestGanttSubtitle: document.querySelector(
    "#model-test-gantt-subtitle"
  ),
  modelTestGanttTitle: document.querySelector("#model-test-gantt-title"),
  modelTestRawDetails: document.querySelector("#model-test-raw-details"),
  modelTestSummary: document.querySelector("#model-test-summary"),
  batchTestComparison: document.querySelector("#batch-test-comparison"),
  modelTestStatus: document.querySelector("#model-test-status"),
  modelTestViewButton: document.querySelector("#model-test-view-button"),
  managementEfficiencyPage: document.querySelector(
    "#management-efficiency-page"
  ),
  managementEfficiencyViewButton: document.querySelector(
    "#management-efficiency-view-button"
  ),
  managementOpenDatasets: document.querySelector(
    "#management-open-datasets"
  ),
  managementDatasetSelectionSummary: document.querySelector(
    "#management-dataset-selection-summary"
  ),
  managementDatasetsDialog: document.querySelector(
    "#management-datasets-dialog"
  ),
  managementDatasetsDialogClose: document.querySelector(
    "#management-datasets-dialog-close"
  ),
  managementDatasetsDialogCancel: document.querySelector(
    "#management-datasets-dialog-cancel"
  ),
  managementDatasetsDialogConfirm: document.querySelector(
    "#management-datasets-dialog-confirm"
  ),
  managementDatasetsDialogList: document.querySelector(
    "#management-datasets-dialog-list"
  ),
  managementDatasetSearch: document.querySelector(
    "#management-dataset-search"
  ),
  managementDatasetSelectAll: document.querySelector(
    "#management-dataset-select-all"
  ),
  managementDatasetDialogCount: document.querySelector(
    "#management-dataset-dialog-count"
  ),
  managementInitialScheduleStrategy: document.querySelector(
    "#management-initial-schedule-strategy"
  ),
  managementEfficiencyStatus: document.querySelector(
    "#management-efficiency-status"
  ),
  runManagementEfficiencyButton: document.querySelector(
    "#run-management-efficiency-button"
  ),
  managementAnomalySeed: document.querySelector(
    "#management-anomaly-seed"
  ),
  managementOrderAnomalyEnabled: document.querySelector(
    "#management-order-anomaly-enabled"
  ),
  managementOrderEventCountMin: document.querySelector(
    "#management-order-event-count-min"
  ),
  managementOrderEventCountMax: document.querySelector(
    "#management-order-event-count-max"
  ),
  managementJobsPerOrderMin: document.querySelector(
    "#management-jobs-per-order-min"
  ),
  managementJobsPerOrderMax: document.querySelector(
    "#management-jobs-per-order-max"
  ),
  manualManagementKpis: document.querySelector(
    "#manual-management-kpis"
  ),
  closedManagementKpis: document.querySelector(
    "#closed-management-kpis"
  ),
  closedLoopMethodSummary: document.querySelector(
    "#closed-loop-method-summary"
  ),
  managementComparisonDeltas: document.querySelector(
    "#management-comparison-deltas"
  ),
  managementDualMetricCards: document.querySelector(
    "#management-dual-metric-cards"
  ),
  managementEventCounts: document.querySelector(
    "#management-event-counts"
  ),
  managementDatasetResults: document.querySelector(
    "#management-dataset-results"
  ),
  managementProgressDetails: document.querySelector(
    "#management-progress-details"
  ),
  managementProgressSummary: document.querySelector(
    "#management-progress-summary"
  ),
  managementInstanceProgressList: document.querySelector(
    "#management-instance-progress-list"
  ),
  managementGanttManual: document.querySelector(
    "#management-gantt-manual"
  ),
  managementGanttClosed: document.querySelector(
    "#management-gantt-closed"
  ),
  managementGanttManualMakespan: document.querySelector(
    "#management-gantt-manual-makespan"
  ),
  managementGanttClosedMakespan: document.querySelector(
    "#management-gantt-closed-makespan"
  ),
  managementGanttComparisonSection: document.querySelector(
    "#management-gantt-comparison-section"
  ),
  managementGanttDatasetTitle: document.querySelector(
    "#management-gantt-dataset-title"
  ),
  managementCallOutput: document.querySelector(
    "#management-call-output"
  ),
  motorModelPanel: document.querySelector("#motor-model-panel"),
  motorModelTab: document.querySelector("#motor-model-tab"),
  motorTestCaseId: document.querySelector("#motor-test-case-id"),
  motorTestImpact: document.querySelector("#motor-test-impact"),
  motorTestMode: document.querySelector("#motor-test-mode"),
  runMotorModelTestButton: document.querySelector(
    "#run-motor-model-test-button"
  ),
  runMotorSuiteTestButton: document.querySelector(
    "#run-motor-suite-test-button"
  ),
  monitorPage: document.querySelector("#monitor-page"),
  monitorViewButton: document.querySelector("#monitor-view-button"),
  manualJobInsertButton: document.querySelector(
    "#manual-job-insert-button"
  ),
  machineLanes: document.querySelector("#machine-lanes"),
  makespan: document.querySelector("#makespan"),
  orderCount: document.querySelector("#order-count"),
  orderList: document.querySelector("#order-list"),
  orderListPanel: document.querySelector("#order-list-panel"),
  orderListToggle: document.querySelector("#order-list-toggle"),
  pauseButton: document.querySelector("#pause-button"),
  playhead: document.querySelector("#playhead"),
  processTabs: document.querySelector("#process-tabs"),
  reoptimizeButton: document.querySelector("#reoptimize-button"),
  reoptimizerSelect: document.querySelector("#reoptimizer-select"),
  runAnomalyModelTestButton: document.querySelector(
    "#run-anomaly-model-test-button"
  ),
  runConstructionModelTestButton: document.querySelector(
    "#run-construction-model-test-button"
  ),
  runHlsModelTestButton: document.querySelector(
    "#run-hls-model-test-button"
  ),
  runLnsModelTestButton: document.querySelector(
    "#run-lns-model-test-button"
  ),
  runScrewModelTestButton: document.querySelector(
    "#run-screw-model-test-button"
  ),
  runScrewSuiteTestButton: document.querySelector(
    "#run-screw-suite-test-button"
  ),
  screwModelPanel: document.querySelector("#screw-model-panel"),
  screwModelTab: document.querySelector("#screw-model-tab"),
  screwTestCaseId: document.querySelector("#screw-test-case-id"),
  screwTestImpact: document.querySelector("#screw-test-impact"),
  screwTestMode: document.querySelector("#screw-test-mode"),
  clearModelTestResultButton: document.querySelector(
    "#clear-model-test-result-button"
  ),
  scheduleTab: document.querySelector("#schedule-tab"),
  scheduleView: document.querySelector("#schedule-view"),
  speedSelect: document.querySelector("#speed-select"),
  startButton: document.querySelector("#start-button"),
  stopButton: document.querySelector("#stop-button"),
  timeAxis: document.querySelector("#time-axis"),
  timelineBody: document.querySelector("#timeline-body"),
  toggleGlobalControls: document.querySelector("#toggle-global-controls"),
  totalEnergy: document.querySelector("#total-energy"),
  topbar: document.querySelector(".topbar"),
  runToolbar: document.querySelector(".run-toolbar"),
};

const LOCAL_INFERENCE_UI_SPECS = [
  {
    kind: "stamping",
    label: "冲压异常检测",
    tab: document.querySelector("#stamping-model-tab"),
    panel: document.querySelector("#stamping-model-panel"),
    caseInput: document.querySelector("#stamping-test-case-id"),
    modeSelect: null,
    impactSelect: null,
    runButton: document.querySelector("#run-stamping-model-test-button"),
    suiteButton: document.querySelector("#run-stamping-suite-test-button"),
  },
  {
    kind: "welding",
    label: "焊装异常检测",
    tab: document.querySelector("#welding-model-tab"),
    panel: document.querySelector("#welding-model-panel"),
    caseInput: document.querySelector("#welding-test-case-id"),
    modeSelect: null,
    impactSelect: null,
    runButton: document.querySelector("#run-welding-model-test-button"),
    suiteButton: document.querySelector("#run-welding-suite-test-button"),
  },
  {
    kind: "coating",
    label: "涂装异常检测",
    tab: document.querySelector("#coating-model-tab"),
    panel: document.querySelector("#coating-model-panel"),
    caseInput: document.querySelector("#coating-test-case-id"),
    modeSelect: null,
    impactSelect: null,
    runButton: document.querySelector("#run-coating-model-test-button"),
    suiteButton: document.querySelector("#run-coating-suite-test-button"),
  },
  {
    kind: "final_assembly",
    label: "总装异常检测",
    tab: document.querySelector("#final-assembly-model-tab"),
    panel: document.querySelector("#final-assembly-model-panel"),
    caseInput: document.querySelector("#final-assembly-test-case-id"),
    modeSelect: null,
    impactSelect: null,
    runButton: document.querySelector(
      "#run-final-assembly-model-test-button"
    ),
    suiteButton: document.querySelector(
      "#run-final-assembly-suite-test-button"
    ),
  },
];

const LOCAL_INFERENCE_OUR_METHOD_NAMES = {
  stamping: "HPF",
  welding: "MotorFusionNet",
  coating: "ThermoFlow-Net",
  final_assembly: "StageFusionNet",
};

const app = {
  after: 0,
  generation: null,
  horizon: 100,
  visibleSpan: 100,
  currentTime: 0,
  serverTime: 0,
  lastServerTime: 0,
  lastSyncAt: performance.now(),
  lastAxisRenderAt: 0,
  lastFrameRenderAt: 0,
  datasetsReady: false,
  datasetCatalog: [],
  constructionMethods: [
    "FIFO_SPT",
    "FIFO_EET",
    "MOPNR_SPT",
    "MOPNR_EET",
    "MWKR_SPT",
    "MWKR_EET",
    "InfluenceAwareConstruct",
  ],
  displayPercent: 100,
  speed: 5,
  status: "idle",
  lanes: new Map(),
  bars: new Map(),
  transportSegments: new Map(),
  materialAnomalyIntervals: new Map(),
  pendingMaterialAnomalyEvents: new Map(),
  pendingMaterialAnomalyOperations: new Map(),
  nextOperationStart: new Map(),
  pendingSignatures: new Map(),
  transportPlanSignature: null,
  lastPendingQueueRenderAt: 0,
  planRevision: null,
  jobGroupOpen: { ...DEFAULT_JOB_GROUP_OPEN },
  jobGroups: new Map(),
  jobListRefreshPaused: false,
  jobStates: [],
  selectedJobId: null,
  jobDetail: null,
  jobDetailLoading: false,
  jobDetailError: null,
  jobDetailLastFetchAt: 0,
  jobDetailRequestSeq: 0,
  orderBatches: [],
  orderListSignature: null,
  cancelRequestPending: false,
  anomalyCount: 0,
  anomalyHandlingEnabled: false,
  machineStates: [],
  processCatalog: [],
  processCatalogSignature: null,
  processTabButtons: new Map(),
  processPlans: new Map(),
  processMachineStates: new Map(),
  activeProcessId: 1,
  latestSnapshot: null,
  machineCards: new Map(),
  machineDetection: new Map(),
  materialCatalog: {},
  detectionBuffers: new Map(),
  detectionMachines: [],
  detectionPredictions: new Map(),
  detectionProtocol: "legacy",
  detectionMachineCount: null,
  detectionProcessId: null,
  detectionInitialT: 0,
  detectionFields: [],
  detectionHistoryPoints: 60,
  detectionPredictionHorizon: 20,
  detectionPredictionInterval: 5,
  detectionLastPredictionT: null,
  detectionPredictionError: null,
  detectionPollInterval: 1000,
  detectionT: 0,
  detectionTimer: null,
  detectionLoading: false,
  detectionInitializing: false,
  detectionStreamGeneration: null,
  detectionError: null,
  detectionUnavailableProcessId: null,
  activeTab: "schedule",
  activePage: "monitor",
  activeModelTestTab: "stamping",
  managementConfig: null,
  managementRunning: false,
  managementProgressTimer: null,
  managementSelectedDatasetIds: new Set(),
  managementDraftDatasetIds: new Set(),
  managementSelectedResult: null,
  managementGanttCharts: [],
  anomalyContextByProcess: new Map(),
  anomalyEventChartInstance: null,
  anomalyFutureChartInstance: null,
  anomalyHeatmapChartInstance: null,
  anomalySignalChartInstance: null,
  hlsGanttChartInstance: null,
  localInferenceAccuracyChartInstance: null,
  batchComparisonCharts: [],
  hlsGanttMachineIds: [],
  hlsGanttRows: [],
  hlsGanttTransportRows: [],
  reoptimizationAnimationRunning: false,
};
let pollTimer = null;

function formatTime(value) {
  return Number(value || 0).toFixed(value < 10 ? 1 : 0);
}

function operationKey(jobId, operationId) {
  return `${jobId}-${operationId}`;
}

function operationDisplayIndex(operation) {
  if (
    operation.stage_operation_id !== null
    && operation.stage_operation_id !== undefined
  ) {
    const stageOperationId = Number(operation.stage_operation_id);
    if (Number.isFinite(stageOperationId)) {
      return stageOperationId;
    }
  }
  return operation.operation_id;
}

function operationDisplayName(operation) {
  return `J${operation.job_id}-O${operationDisplayIndex(operation)}`;
}

function operationDisplayTitle(operation) {
  const stageIndex = operationDisplayIndex(operation);
  const globalIndex = Number(operation.operation_id);
  const globalSuffix = stageIndex === globalIndex
    ? ""
    : ` / 全局工序 O${globalIndex}`;
  return `作业 ${operation.job_id} / 工艺内工序 O${stageIndex}${globalSuffix}`;
}

function jobHue(jobId) {
  return (185 + Number(jobId) * 137.508) % 360;
}

function formatMachineDisplayId(machineNumber) {
  const normalized = Math.max(1, Number(machineNumber) || 1);
  return `M${String(normalized).padStart(2, "0")}`;
}

function processLocalMachineDisplayId(machineId, stageId = null) {
  const process = app.processCatalog.find(
    (item) => Number(item.id) === Number(stageId),
  ) || currentProcessDefinition();
  const localMachineNumber = Math.max(
    1,
    Number(machineId) - Number(process.machine_offset || 0) + 1,
  );
  return formatMachineDisplayId(localMachineNumber);
}

function resetView() {
  app.after = 0;
  app.lanes.clear();
  app.bars.clear();
  app.transportSegments.clear();
  app.materialAnomalyIntervals.clear();
  app.pendingMaterialAnomalyEvents.clear();
  app.pendingMaterialAnomalyOperations.clear();
  app.nextOperationStart.clear();
  app.pendingSignatures.clear();
  app.transportPlanSignature = null;
  app.lastPendingQueueRenderAt = 0;
  app.planRevision = null;
  app.jobGroupOpen = { ...DEFAULT_JOB_GROUP_OPEN };
  app.jobGroups.clear();
  app.jobListRefreshPaused = false;
  app.jobStates = [];
  app.selectedJobId = null;
  app.jobDetail = null;
  app.jobDetailLoading = false;
  app.jobDetailError = null;
  app.jobDetailLastFetchAt = 0;
  app.jobDetailRequestSeq += 1;
  app.orderBatches = [];
  app.orderListSignature = null;
  app.cancelRequestPending = false;
  app.anomalyCount = 0;
  app.machineStates = [];
  app.processCatalog = [];
  app.processCatalogSignature = null;
  app.processTabButtons.clear();
  app.processPlans.clear();
  app.processMachineStates.clear();
  app.activeProcessId = 1;
  app.latestSnapshot = null;
  app.horizon = 100;
  app.visibleSpan = 100;
  app.currentTime = 0;
  app.serverTime = 0;
  app.lastServerTime = 0;
  app.lastSyncAt = performance.now();
  app.lastAxisRenderAt = 0;
  app.lastFrameRenderAt = 0;
  app.displayPercent = 100;
  elements.machineLanes.replaceChildren();
  elements.anomalyList.replaceChildren();
  const anomalyEmpty = document.createElement("div");
  anomalyEmpty.className = "empty-state";
  anomalyEmpty.textContent = "暂无异常事件";
  elements.anomalyList.append(anomalyEmpty);
  elements.jobList.replaceChildren();
  resetJobDetailPanel();
  elements.orderList.replaceChildren();
  elements.processTabs.replaceChildren();
  elements.materialBoardGrid.replaceChildren();
  elements.anomalyCount.textContent = "0";
  elements.jobCount.textContent = "0";
  elements.timelineBody.scrollTop = 0;
  setDashboardTab(app.activeTab);
  window.KGPanel?.reset?.();
}

function setDashboardTab(tab) {
  const validTabs = new Set([
    "schedule",
    "machine-board",
    "material-board",
    "kg-board",
  ]);
  app.activeTab = validTabs.has(tab) ? tab : "schedule";
  const showingSchedule = app.activeTab === "schedule";
  const showingMachineBoard = app.activeTab === "machine-board";
  const showingMaterialBoard = app.activeTab === "material-board";
  const showingKgBoard = app.activeTab === "kg-board";
  elements.scheduleView.classList.toggle("hidden", !showingSchedule);
  elements.machineBoardView.classList.toggle(
    "hidden",
    !showingMachineBoard,
  );
  elements.materialBoardView.classList.toggle(
    "hidden",
    !showingMaterialBoard,
  );
  elements.kgBoardView?.classList.toggle("hidden", !showingKgBoard);
  elements.scheduleTab.classList.toggle("active", showingSchedule);
  elements.machineBoardTab.classList.toggle(
    "active",
    showingMachineBoard,
  );
  elements.materialBoardTab.classList.toggle(
    "active",
    showingMaterialBoard,
  );
  elements.kgBoardTab?.classList.toggle("active", showingKgBoard);
  elements.scheduleTab.setAttribute(
    "aria-selected",
    String(showingSchedule),
  );
  elements.machineBoardTab.setAttribute(
    "aria-selected",
    String(showingMachineBoard),
  );
  elements.materialBoardTab.setAttribute(
    "aria-selected",
    String(showingMaterialBoard),
  );
  elements.kgBoardTab?.setAttribute(
    "aria-selected",
    String(showingKgBoard),
  );
  if (showingMachineBoard) {
    syncDetectionWithSimulation(app.status);
    window.requestAnimationFrame(() => {
      renderMachineDetectionCharts();
      resizeMachineCharts();
    });
  } else if (showingMaterialBoard) {
    renderMaterialInventoryBoard();
  } else if (showingKgBoard) {
    window.KGPanel?.onTabActivated?.(app.activeProcessId);
  }
}

function setGlobalControlsExpanded(expanded) {
  const isExpanded = Boolean(expanded);
  elements.globalOperationControls?.classList.toggle(
    "collapsed",
    !isExpanded,
  );
  elements.runToolbar?.classList.toggle("actions-expanded", isExpanded);
  elements.toggleGlobalControls?.setAttribute(
    "aria-expanded",
    String(isExpanded),
  );
  if (elements.toggleGlobalControls) {
    const label = isExpanded ? "收起操作" : "展开操作";
    elements.toggleGlobalControls.setAttribute("aria-label", label);
    elements.toggleGlobalControls.setAttribute("title", label);
  }
}

function setModelTestStatus(text, status = "idle") {
  elements.modelTestStatus.textContent = text;
  elements.modelTestStatus.className = `status-pill ${status}`;
}

function showModelTestResult(payload) {
  elements.modelTestOutput.textContent = typeof payload === "string"
    ? payload
    : JSON.stringify(payload, null, 2);
}

function clearHlsGantt() {
  if (app.hlsGanttChartInstance) {
    app.hlsGanttChartInstance.dispose();
    app.hlsGanttChartInstance = null;
  }
  elements.hlsGanttChart.replaceChildren();
  hideHlsGanttTooltip();
  elements.hlsGanttSection.classList.add("hidden");
  elements.hlsGanttSection.classList.remove("our-method-chart");
  elements.modelTestGanttTitle.classList.remove("our-method-highlight");
  app.hlsGanttMachineIds = [];
  app.hlsGanttRows = [];
  app.hlsGanttTransportRows = [];
}

function clearLocalInferenceChart() {
  if (app.localInferenceAccuracyChartInstance) {
    app.localInferenceAccuracyChartInstance.dispose();
    app.localInferenceAccuracyChartInstance = null;
  }
  elements.localInferenceAccuracyChart?.replaceChildren();
  elements.localInferenceVisualization?.classList.add("hidden");
}

function resetModelTestResult() {
  clearHlsGantt();
  clearLocalInferenceChart();
  clearAnomalyTestVisualization();
  window.KGPanel?.resetModelTestResult?.();
  elements.modelTestSummary.replaceChildren();
  elements.modelTestSummary.classList.add("hidden");
  elements.modelTestRawDetails.open = false;
  showModelTestResult("尚未运行模型测试。");
}

function createModelTestSummaryCard(item) {
  const card = document.createElement("article");
  card.className = "model-test-summary-card";
  const hasStructuredContent = (
    Array.isArray(item.metrics)
    || Array.isArray(item.topCandidates)
  );
  if (hasStructuredContent) {
    card.classList.add("model-test-summary-card-structured");
  }
  if (item.className) {
    card.classList.add(item.className);
  }
  if (item.status?.tone) {
    card.dataset.tone = item.status.tone;
  }
  if (item.highlight) {
    card.classList.add("our-method-highlight");
  }
  const label = document.createElement("span");
  label.className = "model-test-summary-card-title";
  label.textContent = item.label;
  card.append(label);
  if (item.badge) {
    card.append(createOurMethodBadge(item.badge));
  }
  if (Array.isArray(item.topCandidates)) {
    const candidateList = document.createElement("div");
    candidateList.className = "local-inference-top5-list";
    for (const candidate of item.topCandidates) {
      const row = document.createElement("div");
      row.className = "local-inference-top5-item";
      row.classList.toggle("is-top1", candidate.rank === 1);
      row.classList.toggle("is-true", candidate.isTrueLabel);
      const score = Number(candidate.score);
      row.style.setProperty(
        "--score",
        `${Number.isFinite(score)
          ? Math.max(0, Math.min(100, score * 100))
          : 0}%`,
      );
      const rank = document.createElement("span");
      rank.className = "local-inference-top5-rank";
      rank.textContent = String(candidate.rank);
      const copy = document.createElement("span");
      copy.className = "local-inference-top5-copy";
      const diagnosis = document.createElement("strong");
      diagnosis.className = "local-inference-top5-diagnosis";
      diagnosis.textContent = candidate.diagnosis || "--";
      copy.append(diagnosis);
      if (
        candidate.label
        && candidate.label !== candidate.diagnosis
      ) {
        const code = document.createElement("small");
        code.className = "local-inference-top5-code";
        code.textContent = candidate.label;
        copy.append(code);
      }
      const probability = document.createElement("span");
      probability.className = "local-inference-top5-score";
      probability.textContent = Number.isFinite(score)
        ? `${(score * 100).toFixed(2)}%`
        : "--";
      row.append(rank, copy, probability);
      candidateList.append(row);
    }
    card.append(candidateList);
  }
  if (Array.isArray(item.metrics)) {
    const metricList = document.createElement("div");
    metricList.className = "model-test-summary-metrics";
    for (const metric of item.metrics) {
      const row = document.createElement("div");
      row.className = "model-test-summary-metric";
      const metricLabel = document.createElement("span");
      metricLabel.textContent = metric.label;
      const metricValue = document.createElement("strong");
      metricValue.textContent = metric.value;
      row.append(metricLabel, metricValue);
      metricList.append(row);
    }
    card.append(metricList);
  } else {
    if (!Array.isArray(item.topCandidates)) {
      const value = document.createElement("strong");
      value.className = "model-test-summary-card-value";
      value.textContent = item.value;
      card.append(value);
    }
  }
  if (item.status) {
    const status = document.createElement("span");
    status.className =
      `model-test-summary-status ${item.status.tone || "neutral"}`;
    status.textContent = item.status.text;
    card.append(status);
  }
  return card;
}

function appendModelTestSummarySection(title, items, className) {
  const section = document.createElement("section");
  section.className = `model-test-summary-section ${className}`;
  const heading = document.createElement("h4");
  heading.className = "model-test-summary-section-title";
  heading.textContent = title;
  const grid = document.createElement("div");
  grid.className = "model-test-summary-section-grid";
  for (const item of items) {
    grid.append(createModelTestSummaryCard(item));
  }
  section.append(heading, grid);
  return section;
}

function renderModelTestSummary(items) {
  elements.modelTestSummary.replaceChildren();
  const modelItems = items.filter((item) => item.status);
  const overviewItems = items.filter((item) => !item.status);
  const showingTopCandidates = items.some(
    (item) => Array.isArray(item.topCandidates),
  );
  const splitLayout = modelItems.length > 0 && overviewItems.length > 0;
  elements.modelTestSummary.classList.toggle("split-layout", splitLayout);
  elements.modelTestSummary.classList.toggle(
    "top5-layout",
    showingTopCandidates,
  );
  if (splitLayout) {
    elements.modelTestSummary.append(
      appendModelTestSummarySection(
        "测试概览",
        overviewItems,
        "overview",
      ),
      appendModelTestSummarySection(
        showingTopCandidates ? "模型 Top-5 诊断结果" : "模型指标",
        modelItems,
        "model-results",
      ),
    );
  } else {
    for (const item of items) {
      elements.modelTestSummary.append(createModelTestSummaryCard(item));
    }
  }
  elements.modelTestSummary.classList.toggle("hidden", items.length === 0);
}

function resizeHlsGanttChart() {
  if (app.hlsGanttChartInstance) {
    app.hlsGanttChartInstance.resize();
  }
}

function hideHlsGanttTooltip() {
  elements.hlsGanttTooltip.classList.add("hidden");
}

function handleHlsGanttMouseMove(event) {
  if (!app.hlsGanttChartInstance) {
    return;
  }
  const point = app.hlsGanttChartInstance.convertFromPixel(
    { gridIndex: 0 },
    [event.offsetX, event.offsetY],
  );
  if (!Array.isArray(point)) {
    hideHlsGanttTooltip();
    return;
  }
  const time = Number(point[0]);
  let machineId = null;
  if (
    Number.isInteger(point[1])
    && point[1] >= 0
    && point[1] < app.hlsGanttMachineIds.length
  ) {
    machineId = app.hlsGanttMachineIds[point[1]];
  } else if (typeof point[1] === "string") {
    const match = point[1].match(/^M(\d+)$/);
    if (match) {
      machineId = Number(match[1]);
    }
  }
  if (!Number.isFinite(time) || machineId === null) {
    hideHlsGanttTooltip();
    return;
  }
  const row = app.hlsGanttRows.find(
    (item) => (
      item.machine_id === machineId
      && time >= item.start_time - 1e-9
      && time <= item.end_time + 1e-9
    ),
  );
  if (!row) {
    const transport = app.hlsGanttTransportRows.find(
      (item) => (
        item.source_machine_id === machineId
        && time >= item.transport_start_time - 1e-9
        && time <= item.transport_end_time + 1e-9
      ),
    );
    if (!transport) {
      hideHlsGanttTooltip();
      return;
    }
    const tooltip = elements.hlsGanttTooltip;
    tooltip.textContent = [
      `运输 M${transport.source_machine_id}`
        + ` → M${transport.target_machine_id}`,
      `作业 J${transport.job_id} · `
        + `工序 O${transport.operation_index + 1} 前运输`,
      `开始：${formatTime(transport.transport_start_time)}`,
      `结束：${formatTime(transport.transport_end_time)}`,
      `运输时间：${formatTime(transport.transport_time)}`,
    ].join("\n");
    tooltip.classList.remove("hidden");
    positionHlsGanttTooltip(event, tooltip);
    return;
  }
  const tooltip = elements.hlsGanttTooltip;
  tooltip.textContent = [
    `机器 M${row.machine_id}`,
    `作业 J${row.job_id} · 工序 O${row.operation_index + 1}`,
    `开始：${formatTime(row.start_time)}`,
    `结束：${formatTime(row.end_time)}`,
    `加工时间：${formatTime(row.end_time - row.start_time)}`,
  ].join("\n");
  tooltip.classList.remove("hidden");
  positionHlsGanttTooltip(event, tooltip);
}

function positionHlsGanttTooltip(event, tooltip) {
  const container = elements.hlsGanttChart;
  const parent = container.parentElement;
  const originX = container.offsetLeft;
  const originY = container.offsetTop;
  const left = Math.min(
    Math.max(originX + event.offsetX + 14, 8),
    parent.clientWidth - tooltip.offsetWidth - 8,
  );
  const top = Math.min(
    Math.max(originY + event.offsetY + 14, 8),
    parent.clientHeight - tooltip.offsetHeight - 8,
  );
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function renderHlsGantt(schedule, options = {}) {
  const rows = (schedule || []).filter(
    (row) => (
      Number.isFinite(Number(row.machine_id))
      && Number.isFinite(Number(row.start_time))
      && Number.isFinite(Number(row.end_time))
    ),
  );
  if (rows.length === 0 || typeof echarts === "undefined") {
    clearHlsGantt();
    return;
  }
  const machineIds = [...new Set(
    rows.map((row) => Number(row.machine_id)),
  )].sort((left, right) => left - right);
  const machineIndexes = new Map(
    machineIds.map((machineId, index) => [machineId, index]),
  );
  const chartRows = rows.map((row) => ({
    ...row,
    machine_id: Number(row.machine_id),
    start_time: Number(row.start_time),
    end_time: Number(row.end_time),
    job_id: Number(row.job_id),
    operation_index: Number(
      row.operation_index ?? row.operation_id,
    ),
  }));
  const transportRows = (schedule || [])
    .filter(
      (row) => (
        Number.isFinite(Number(row.transport_source_machine_id))
        && Number.isFinite(Number(row.transport_target_machine_id))
        && Number.isFinite(Number(row.transport_start_time))
        && Number.isFinite(Number(row.transport_end_time))
        && Number(row.transport_time) > 0
      ),
    )
    .map((row) => ({
      ...row,
      source_machine_id: Number(row.transport_source_machine_id),
      target_machine_id: Number(row.transport_target_machine_id),
      transport_start_time: Number(row.transport_start_time),
      transport_end_time: Number(row.transport_end_time),
      transport_time: Number(row.transport_time),
      job_id: Number(row.job_id),
      operation_index: Number(
        row.operation_index ?? row.operation_id,
      ),
    }));
  clearHlsGantt();
  app.hlsGanttMachineIds = machineIds;
  app.hlsGanttRows = chartRows;
  app.hlsGanttTransportRows = transportRows;
  elements.modelTestGanttTitle.replaceChildren(
    document.createTextNode(options.title || "调度甘特图"),
  );
  elements.modelTestGanttTitle.classList.toggle(
    "our-method-highlight",
    Boolean(options.ourMethod),
  );
  if (options.ourMethod) {
    elements.modelTestGanttTitle.append(createOurMethodBadge());
  }
  elements.modelTestGanttSubtitle.textContent =
    options.subtitle || "按机器展示工序开始与结束时间";
  elements.hlsGanttSection.classList.toggle(
    "our-method-chart",
    Boolean(options.ourMethod),
  );
  elements.hlsGanttSection.classList.remove("hidden");
  app.hlsGanttChartInstance = echarts.init(
    elements.hlsGanttChart,
    null,
    { renderer: "canvas" },
  );
  app.hlsGanttChartInstance.setOption({
    animation: false,
    backgroundColor: "transparent",
    grid: {
      left: 74,
      right: 20,
      top: 24,
      bottom: 62,
    },
    tooltip: { show: false },
    dataZoom: [
      { type: "inside", xAxisIndex: 0 },
      {
        type: "slider",
        xAxisIndex: 0,
        height: 17,
        bottom: 12,
        borderColor: "rgba(120,178,194,0.2)",
        fillerColor: "rgba(48,216,210,0.16)",
        textStyle: {
          color: "#355563",
          fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
          fontWeight: 600,
        },
      },
    ],
    xAxis: {
      type: "value",
      name: "时间",
      nameTextStyle: {
        color: "#355563",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisLabel: {
        color: "#45636f",
        fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      splitLine: { lineStyle: { color: "rgba(120,178,194,0.09)" } },
    },
    yAxis: {
      type: "category",
      data: machineIds.map((machineId) => `M${machineId}`),
      axisLabel: {
        color: "#355563",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisTick: { show: false },
      axisLine: { lineStyle: { color: "rgba(120,178,194,0.2)" } },
      splitLine: { show: true, lineStyle: { color: "rgba(120,178,194,0.08)" } },
    },
    series: [{
      type: "custom",
      silent: true,
      hoverAnimation: false,
      emphasis: { disabled: true },
      select: { disabled: true },
      renderItem: (params, api) => {
        const machineIndex = api.value(0);
        const start = api.coord([api.value(1), machineIndex]);
        const end = api.coord([api.value(2), machineIndex]);
        const laneHeight = api.size([0, 1])[1];
        const height = laneHeight * 0.58;
        const width = Math.max(1, end[0] - start[0]);
        const jobId = Number(api.value(3));
        const operationNumber = Number(api.value(4));
        const children = [{
          type: "rect",
          shape: {
            x: start[0],
            y: start[1] - height / 2,
            width,
            height,
            r: 3,
          },
          style: {
            fill: `hsl(${jobHue(jobId)} 68% 45%)`,
            stroke: `hsl(${jobHue(jobId)} 78% 70%)`,
            lineWidth: 1,
          },
        }];
        if (width > 54) {
          children.push({
            type: "text",
            silent: true,
            style: {
              text: `J${jobId}-O${operationNumber}`,
              x: start[0] + 4,
              y: start[1],
              fill: "#ffffff",
              font: `700 ${10 * MODEL_TEST_CHART_FONT_SCALE}px "Segoe UI", sans-serif`,
              verticalAlign: "middle",
            },
          });
        }
        return {
          type: "group",
          silent: false,
          children,
        };
      },
      encode: { x: [1, 2], y: 0 },
      data: chartRows.map((row) => ({
        value: [
          machineIndexes.get(row.machine_id),
          row.start_time,
          row.end_time,
          row.job_id,
          row.operation_index + 1,
        ],
        row,
      })),
    }, {
      type: "custom",
      silent: true,
      hoverAnimation: false,
      emphasis: { disabled: true },
      select: { disabled: true },
      renderItem: (params, api) => {
        const machineIndex = api.value(0);
        const start = api.coord([api.value(1), machineIndex]);
        const end = api.coord([api.value(2), machineIndex]);
        const laneHeight = api.size([0, 1])[1];
        const height = Math.max(2, laneHeight * 0.14);
        const width = Math.max(1, end[0] - start[0]);
        const sourceMachine = Number(api.value(3));
        const targetMachine = Number(api.value(4));
        const children = [{
          type: "rect",
          shape: {
            x: start[0],
            y: start[1] + laneHeight * 0.18,
            width,
            height,
            r: 2,
          },
          style: {
            fill: "rgba(246, 174, 74, 0.78)",
            stroke: "rgba(255, 210, 135, 0.9)",
            lineWidth: 1,
          },
        }];
        if (width > 64) {
          children.push({
            type: "text",
            silent: true,
            style: {
              text: `M${sourceMachine}→M${targetMachine}`,
              x: start[0] + 3,
              y: start[1] + laneHeight * 0.18 + height / 2,
              fill: "#fff4df",
              font: `700 ${9 * MODEL_TEST_CHART_FONT_SCALE}px "Segoe UI", sans-serif`,
              verticalAlign: "middle",
            },
          });
        }
        return {
          type: "group",
          silent: false,
          children,
        };
      },
      encode: { x: [1, 2], y: 0 },
      data: transportRows.map((row) => ({
        value: [
          machineIndexes.get(row.source_machine_id),
          row.transport_start_time,
          row.transport_end_time,
          row.source_machine_id,
          row.target_machine_id,
        ],
        row,
      })),
    }],
  });
  const zr = app.hlsGanttChartInstance.getZr();
  zr.on("mousemove", handleHlsGanttMouseMove);
  zr.on("globalout", hideHlsGanttTooltip);
  window.requestAnimationFrame(resizeHlsGanttChart);
}

function formatAnomalyProbability(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return "--";
  }
  return Math.abs(number) >= 0.9999
    ? number.toFixed(6)
    : number.toFixed(4);
}

function standardizeAnomalyWindow(rows) {
  if (!Array.isArray(rows) || rows.length === 0) {
    return {
      zRows: [],
      means: [],
      deviations: [],
      constants: [],
    };
  }
  const width = rows[0].length;
  const means = [];
  const deviations = [];
  const constants = [];
  for (let column = 0; column < width; column += 1) {
    const values = rows.map((row) => Number(row[column]));
    const finite = values.filter(Number.isFinite);
    const mean = finite.length > 0
      ? finite.reduce((sum, value) => sum + value, 0) / finite.length
      : 0;
    const variance = finite.length > 0
      ? finite.reduce(
        (sum, value) => sum + (value - mean) ** 2,
        0,
      ) / finite.length
      : 0;
    const deviation = Math.sqrt(variance);
    means.push(mean);
    deviations.push(deviation);
    constants.push(deviation < 1e-9);
  }
  const zRows = rows.map((row) => row.map((value, column) => {
    const number = Number(value);
    if (!Number.isFinite(number) || constants[column]) {
      return 0;
    }
    return Math.max(
      -3,
      Math.min(3, (number - means[column]) / deviations[column]),
    );
  }));
  return { zRows, means, deviations, constants };
}

function disposeAnomalyChart(property) {
  if (app[property]) {
    app[property].dispose();
    app[property] = null;
  }
}

function clearAnomalyTestVisualization() {
  disposeAnomalyChart("anomalyHeatmapChartInstance");
  disposeAnomalyChart("anomalySignalChartInstance");
  disposeAnomalyChart("anomalyFutureChartInstance");
  disposeAnomalyChart("anomalyEventChartInstance");
  elements.anomalyKpiGrid.replaceChildren();
  elements.anomalyEventTable.replaceChildren();
  elements.anomalyWindowHeatmap.replaceChildren();
  elements.anomalyKeySignalsChart.replaceChildren();
  elements.anomalyFutureLabels.replaceChildren();
  elements.anomalyEventTimeline.replaceChildren();
  elements.anomalyEvidenceNote.textContent = "";
  elements.anomalyResultContext.textContent = "等待模型输出";
  elements.anomalyTestVisualization.classList.add("hidden");
}

function resizeAnomalyTestCharts() {
  for (const property of [
    "anomalyHeatmapChartInstance",
    "anomalySignalChartInstance",
    "anomalyFutureChartInstance",
    "anomalyEventChartInstance",
  ]) {
    app[property]?.resize();
  }
}

function appendAnomalyKpi(label, value, detail, tone = "") {
  const card = document.createElement("article");
  card.className = "anomaly-kpi";
  if (tone) {
    card.dataset.tone = tone;
  }
  const key = document.createElement("span");
  key.textContent = label;
  const main = document.createElement("strong");
  main.textContent = value;
  const note = document.createElement("small");
  note.textContent = detail;
  card.append(key, main, note);
  elements.anomalyKpiGrid.append(card);
}

function renderAnomalyKpis(result) {
  const summary = result.summary || {};
  const prediction = result.predictions?.[0] || result;
  const probability = Number(
    summary.probability ?? prediction.probability
  );
  const threshold = Number(
    summary.threshold ?? prediction.threshold
  );
  const margin = Number(
    summary.threshold_margin ?? probability - threshold
  );
  const alarm = Boolean(
    summary.is_alarm ?? prediction.is_alarm
  );
  const truthLabel = summary.truth_label;
  const warn = summary.warn;
  const futureCount = Number(summary.future_fault_count || 0);
  const futurePoints = Number(summary.future_point_count || 0);
  const futureRatio = Number(summary.future_fault_ratio || 0);
  const currentEvent = summary.current_event;
  const nextEvent = summary.next_event;
  const nextDelta = summary.next_event_delta;

  elements.anomalyKpiGrid.replaceChildren();
  appendAnomalyKpi(
    "异常概率",
    formatAnomalyProbability(probability),
    `模型 sigmoid 原始输出`,
    alarm ? "alarm" : "good",
  );
  appendAnomalyKpi(
    "模型判定",
    alarm ? "告警" : "正常",
    `阈值 ${formatAnomalyProbability(threshold)}`,
    alarm ? "alarm" : "good",
  );
  appendAnomalyKpi(
    "阈值余量",
    `${margin >= 0 ? "+" : ""}${formatAnomalyProbability(margin)}`,
    margin >= 0 ? "高于决策阈值" : "低于决策阈值",
    margin >= 0 ? "alarm" : "good",
  );
  appendAnomalyKpi(
    "当前真值",
    truthLabel === 1 ? "故障中" : truthLabel === 0 ? "正常" : "无数据",
    warn === 1 ? "处于未来故障预警区" : "当前无预警标签",
    truthLabel === 1 ? "alarm" : warn === 1 ? "warn" : "good",
  );
  appendAnomalyKpi(
    "未来故障点",
    `${futureCount} / ${futurePoints}`,
    futurePoints > 0
      ? `预测范围内占比 ${(futureRatio * 100).toFixed(1)}%`
      : "未来标签不可用",
    futureCount > 0 ? "alarm" : "good",
  );
  appendAnomalyKpi(
    "最近故障",
    currentEvent ? "区间内" : nextEvent ? `T+${nextDelta}` : "范围外",
    currentEvent
      ? `T${currentEvent.start} → T${currentEvent.end}`
      : nextEvent
        ? `下一事件 T${nextEvent.start}`
        : `共 ${summary.event_count || 0} 个历史事件`,
    currentEvent ? "alarm" : nextEvent ? "warn" : "",
  );
}

function renderAnomalyWindowHeatmap(result) {
  const windowPayload = result.window?.window;
  const rows = windowPayload?.data || [];
  const features = windowPayload?.features || [];
  if (
    rows.length === 0
    || features.length === 0
    || typeof window.echarts === "undefined"
  ) {
    elements.anomalyWindowHeatmap.textContent = "输入窗口不可用";
    elements.anomalyWindowShape.textContent = "--";
    return;
  }
  elements.anomalyWindowShape.textContent =
    `${features.length} × ${rows.length}`;
  const { zRows, constants } = standardizeAnomalyWindow(rows);
  const data = [];
  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    for (
      let featureIndex = 0;
      featureIndex < features.length;
      featureIndex += 1
    ) {
      data.push({
        value: [
          rowIndex,
          featureIndex,
          zRows[rowIndex][featureIndex],
        ],
        raw: Number(rows[rowIndex][featureIndex]),
        constant: constants[featureIndex],
        itemStyle: constants[featureIndex]
          ? { color: "#485561" }
          : undefined,
      });
    }
  }
  disposeAnomalyChart("anomalyHeatmapChartInstance");
  app.anomalyHeatmapChartInstance = window.echarts.init(
    elements.anomalyWindowHeatmap,
    null,
    { renderer: "canvas" },
  );
  app.anomalyHeatmapChartInstance.setOption({
    animation: false,
    backgroundColor: "transparent",
    grid: {
      left: 94,
      right: 14,
      top: 12,
      bottom: 56,
    },
    tooltip: {
      position: "top",
      borderWidth: 0,
      backgroundColor: "rgba(4, 18, 27, 0.96)",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      formatter: (params) => {
        const item = params.data;
        return [
          `<b>${features[item.value[1]]}</b>`,
          `窗口点：${item.value[0]}`,
          `原始值：${Number.isFinite(item.raw) ? item.raw : "--"}`,
          `标准分：${item.constant ? "常量通道" : item.value[2].toFixed(3)}`,
        ].join("<br>");
      },
    },
    xAxis: {
      type: "category",
      data: rows.map((_, index) => String(index)),
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
        interval: Math.max(0, Math.ceil(rows.length / 8) - 1),
      },
      axisTick: { show: false },
      axisLine: { lineStyle: { color: "rgba(120,178,194,0.15)" } },
    },
    yAxis: {
      type: "category",
      data: features,
      inverse: true,
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
        fontFamily: "Cascadia Mono, monospace",
      },
      axisTick: { show: false },
      axisLine: { show: false },
    },
    visualMap: {
      min: -3,
      max: 3,
      calculable: false,
      orient: "horizontal",
      left: "center",
      bottom: 12,
      itemWidth: 110,
      itemHeight: 7,
      text: ["高", "低"],
      textStyle: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      inRange: {
        color: ["#2458a6", "#172a3d", "#a53e4f"],
      },
    },
    series: [{
      type: "heatmap",
      data,
      emphasis: {
        itemStyle: {
          borderColor: "#dffdf7",
          borderWidth: 1,
        },
      },
    }],
  });
}

function renderAnomalySignalChart(result) {
  const windowPayload = result.window?.window;
  const rows = windowPayload?.data || [];
  const features = windowPayload?.features || [];
  if (
    rows.length === 0
    || features.length === 0
    || typeof window.echarts === "undefined"
  ) {
    elements.anomalyKeySignalsChart.textContent = "信号窗口不可用";
    return;
  }
  const requested = [
    "TP2",
    "DV_pressure",
    "Oil_temperature",
    "Motor_current",
  ];
  const selected = requested
    .map((name) => ({
      name,
      index: features.indexOf(name),
    }))
    .filter((item) => item.index >= 0);
  if (selected.length === 0) {
    elements.anomalyKeySignalsChart.textContent = "关键信号不可用";
    return;
  }
  const { zRows } = standardizeAnomalyWindow(rows);
  const colors = ["#30d8d2", "#ffbd59", "#ff667d", "#4a9fff"];
  disposeAnomalyChart("anomalySignalChartInstance");
  app.anomalySignalChartInstance = window.echarts.init(
    elements.anomalyKeySignalsChart,
    null,
    { renderer: "canvas" },
  );
  app.anomalySignalChartInstance.setOption({
    animation: false,
    backgroundColor: "transparent",
    color: colors,
    legend: {
      top: 0,
      right: 4,
      itemWidth: 10,
      itemHeight: 3,
      textStyle: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
    },
    grid: {
      left: 42,
      right: 18,
      top: 36,
      bottom: 32,
    },
    tooltip: {
      trigger: "axis",
      borderWidth: 0,
      backgroundColor: "rgba(4, 18, 27, 0.96)",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      formatter: (items) => {
        const index = items[0]?.dataIndex ?? 0;
        return [
          `<b>窗口点 ${index}</b>`,
          ...selected.map((item) => (
            `${item.name}：${rows[index][item.index]}`
            + `（z=${zRows[index][item.index].toFixed(2)}）`
          )),
        ].join("<br>");
      },
    },
    xAxis: {
      type: "category",
      boundaryGap: false,
      data: rows.map((_, index) => String(index)),
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
        interval: Math.max(0, Math.ceil(rows.length / 8) - 1),
      },
      axisTick: { show: false },
      axisLine: { lineStyle: { color: "rgba(120,178,194,0.15)" } },
    },
    yAxis: {
      type: "value",
      name: "通道标准分",
      nameTextStyle: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      splitLine: {
        lineStyle: { color: "rgba(120,178,194,0.08)" },
      },
    },
    series: selected.map((item, seriesIndex) => ({
      name: item.name,
      type: "line",
      showSymbol: false,
      smooth: false,
      lineStyle: { width: 1.4 },
      emphasis: { focus: "series" },
      data: zRows.map((row) => row[item.index]),
      markLine: seriesIndex === 0 ? {
        silent: true,
        symbol: "none",
        lineStyle: {
          color: "rgba(255,255,255,0.16)",
          type: "dashed",
        },
        label: { show: false },
        data: [{ yAxis: 0 }],
      } : undefined,
    })),
  });
}

function renderAnomalyFutureLabels(result) {
  const frames = result.future?.frames || [];
  const summary = result.summary || {};
  if (frames.length === 0 || typeof window.echarts === "undefined") {
    elements.anomalyFutureLabels.textContent = "未来标签不可用";
    elements.anomalyFutureSummary.textContent = "--";
    return;
  }
  elements.anomalyFutureSummary.textContent =
    `${summary.future_fault_count || 0} / `
    + `${summary.future_point_count || frames.length}`;
  const colors = frames.map((frame) => {
    if (Number(frame.label) === 1) {
      return "#ff667d";
    }
    if (Number(frame.warn) === 1) {
      return "#ffbd59";
    }
    return "#315c67";
  });
  disposeAnomalyChart("anomalyFutureChartInstance");
  app.anomalyFutureChartInstance = window.echarts.init(
    elements.anomalyFutureLabels,
    null,
    { renderer: "canvas" },
  );
  app.anomalyFutureChartInstance.setOption({
    animation: false,
    backgroundColor: "transparent",
    grid: {
      left: 18,
      right: 12,
      top: 18,
      bottom: 30,
    },
    tooltip: {
      trigger: "item",
      borderWidth: 0,
      backgroundColor: "rgba(4, 18, 27, 0.96)",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      formatter: (params) => [
        `<b>时间点 T${params.data.frame.t}</b>`,
        `真值：${params.data.frame.label}`,
        `预警区：${params.data.frame.warn}`,
      ].join("<br>"),
    },
    xAxis: {
      type: "category",
      data: frames.map((frame) => `T${frame.t}`),
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
        interval: frames.length > 10 ? 1 : 0,
      },
      axisTick: { show: false },
      axisLine: { lineStyle: { color: "rgba(120,178,194,0.15)" } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 1,
      show: false,
    },
    series: [{
      type: "bar",
      barWidth: "78%",
      data: frames.map((frame, index) => ({
        value: 1,
        frame,
        itemStyle: {
          color: colors[index],
          borderRadius: [3, 3, 0, 0],
        },
      })),
    }],
  });
}

function renderAnomalyEvents(result) {
  const payload = result.events || {};
  const events = [...(payload.events || [])]
    .map((event, index) => ({ ...event, index }))
    .sort((left, right) => Number(left.start) - Number(right.start));
  const effectiveT = Number(
    result.input_parameters?.t_effective
      ?? result.t_effective
      ?? result.t
      ?? 0
  );
  elements.anomalyEventTable.replaceChildren();
  if (events.length === 0) {
    elements.anomalyEventTimeline.textContent = "无故障事件数据";
    return;
  }

  const nextIndex = events.findIndex(
    (event) => Number(event.start) > effectiveT,
  );
  const indexes = new Set();
  if (nextIndex < 0) {
    indexes.add(events.length - 1);
    indexes.add(events.length - 2);
    indexes.add(events.length - 3);
  } else {
    indexes.add(nextIndex);
    indexes.add(nextIndex - 1);
    indexes.add(nextIndex + 1);
  }
  for (const index of [...indexes]
    .filter((item) => item >= 0 && item < events.length)
    .sort((left, right) => left - right)) {
    const event = events[index];
    const active = effectiveT >= Number(event.start)
      && effectiveT <= Number(event.end);
    const row = document.createElement("div");
    row.className = `anomaly-event-row${active ? " active" : ""}`;
    const label = document.createElement("b");
    label.textContent = `E${event.index + 1}`;
    const period = document.createElement("time");
    period.textContent = `T${event.start} → T${event.end}`;
    const status = document.createElement("span");
    status.textContent = active
      ? "覆盖测试点"
      : Number(event.start) > effectiveT
        ? `+${Number(event.start) - effectiveT}`
        : `-${effectiveT - Number(event.end)}`;
    row.append(label, period, status);
    elements.anomalyEventTable.append(row);
  }

  if (typeof window.echarts === "undefined") {
    elements.anomalyEventTimeline.textContent = "事件时间轴不可用";
    return;
  }
  disposeAnomalyChart("anomalyEventChartInstance");
  app.anomalyEventChartInstance = window.echarts.init(
    elements.anomalyEventTimeline,
    null,
    { renderer: "canvas" },
  );
  app.anomalyEventChartInstance.setOption({
    animation: false,
    backgroundColor: "transparent",
    grid: {
      left: 76,
      right: 18,
      top: 20,
      bottom: 30,
    },
    tooltip: {
      trigger: "item",
      borderWidth: 0,
      backgroundColor: "rgba(4, 18, 27, 0.96)",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      formatter: (params) => {
        const event = params.data?.event
          || events[params.dataIndex];
        if (!event) {
          return "";
        }
        return [
          `<b>故障事件 E${event.index + 1}</b>`,
          `开始：T${event.start}`,
          `结束：T${event.end}`,
          `持续：${Number(event.duration ?? (
            Number(event.end) - Number(event.start)
          ))} 点`,
        ].join("<br>");
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: Math.max(
        Number(events.at(-1)?.end || 0),
        effectiveT,
      ),
      name: "时间点",
      nameTextStyle: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
        formatter: (value) => `T${Math.round(value)}`,
      },
      splitLine: {
        lineStyle: { color: "rgba(120,178,194,0.07)" },
      },
    },
    yAxis: {
      type: "category",
      data: ["真实故障"],
      axisLabel: {
        color: "#355563",
        fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      axisTick: { show: false },
      axisLine: { show: false },
    },
    series: [{
      type: "custom",
      data: events.map((event) => ({
        value: [Number(event.start), Number(event.end), 0],
        event,
      })),
      renderItem: (params, api) => {
        const start = api.coord([api.value(0), 0]);
        const end = api.coord([api.value(1), 0]);
        const height = api.size([0, 1])[1] * 0.46;
        const event = params.data?.event
          || events[params.dataIndex];
        const active = effectiveT >= Number(event.start)
          && effectiveT <= Number(event.end);
        return {
          type: "rect",
          shape: {
            x: start[0],
            y: start[1] - height / 2,
            width: Math.max(2, end[0] - start[0]),
            height,
            r: 3,
          },
          style: {
            fill: active
              ? "#ff667d"
              : "rgba(255,102,125,0.68)",
            stroke: active
              ? "#ffd4da"
              : "rgba(255,102,125,0.36)",
            lineWidth: 1,
          },
        };
      },
      encode: { x: [0, 1], y: 2 },
    }, {
      type: "line",
      data: [],
      symbol: "none",
      silent: true,
      markLine: {
        silent: true,
        symbol: "none",
        lineStyle: {
          color: "#ffbd59",
          width: 1.2,
          type: "dashed",
        },
        label: {
          color: "#ffbd59",
          fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
          formatter: `测试点 T${effectiveT}`,
        },
        data: [{ xAxis: effectiveT }],
      },
    }],
  });
}

function showAnomalyModelResult(payload) {
  const result = payload.result || {};
  const predictions = result.predictions || [];
  const hasDetailedEvidence = Boolean(result.window?.window?.data);
  if (!hasDetailedEvidence) {
    renderModelTestSummary([
      { label: "测试时间", value: String(result.t ?? "--") },
      { label: "检测机器数", value: String(result.machine_count ?? "--") },
      {
        label: "告警机器数",
        value: String(
          predictions.filter((item) => item.is_alarm).length
        ),
      },
    ]);
    clearAnomalyTestVisualization();
    clearHlsGantt();
    showModelTestResult(payload);
    elements.modelTestRawDetails.open = false;
    return;
  }

  renderModelTestSummary([]);
  clearHlsGantt();
  elements.anomalyTestVisualization.classList.remove("hidden");
  const input = result.input_parameters || {};
  const prediction = result.predictions?.[0] || result;
  elements.anomalyResultContext.textContent =
    `冲压 · M${input.machine_id ?? prediction.machine_id ?? 0}`
    + ` · 有效时间点 T${input.t_effective ?? prediction.t_effective}`
    + ` · P=${formatAnomalyProbability(prediction.probability)}`;
  elements.anomalyContractThreshold.textContent =
    formatAnomalyProbability(result.model?.threshold);
  elements.anomalyTestModelName.textContent =
    result.model?.name || "MetroPT CNN-LSTM";
  elements.anomalyTestModelArtifact.textContent =
    `${result.model?.artifact || "metropt_model.pth"}`
    + ` · ${result.model?.device || "cpu"}`;

  renderAnomalyKpis(result);
  renderAnomalyWindowHeatmap(result);
  renderAnomalySignalChart(result);
  renderAnomalyFutureLabels(result);
  renderAnomalyEvents(result);
  const errors = Object.entries(result.evidence_errors || {});
  elements.anomalyEvidenceNote.textContent = errors.length > 0
    ? `部分证据未返回：${errors.map(([name, message]) => (
      `${name}（${message}）`
    )).join("；")}`
    : "热力图与趋势图使用模型窗口内的原始值计算通道标准分；"
      + "概率、判定、阈值和真值均直接来自检测服务，测试不会注入设备异常事件。";
  showModelTestResult(payload);
  elements.modelTestRawDetails.open = false;
  window.requestAnimationFrame(resizeAnomalyTestCharts);
}

function showBatchModelTestResult(results, label, execution = null) {
  renderModelTestSummary([]);
  renderBatchComparison(results, label);
  clearHlsGantt();
  if (execution) {
    const { results: ignoredResults, ...executionSummary } = execution;
    showModelTestResult({
      parallel_execution: displayModelTestMethodName(executionSummary),
      results: displayModelTestMethodName(results),
    });
  } else {
    showModelTestResult(displayModelTestMethodName(results));
  }
  elements.modelTestRawDetails.open = false;
}

const MODEL_METRIC_LABELS = {
  makespan: "M",
  energy: "能耗",
  penalty: "交付",
  delivery_cost: "交付",
  total_energy: "能耗",
  energy_consumption: "能耗",
  earliness_tardiness_cost: "交付",
  combined_objective: "多目标综合成本",
  hypervolume: "HV",
};

function modelTestMetricValue(payload, key) {
  if (key === "hypervolume") {
    return payload?.result?.hypervolume;
  }
  return payload?.result?.objectives?.[key];
}

function modelTestMetricKeys(results) {
  const keys = [...new Set(results.flatMap((payload) => (
    Object.keys(payload.result?.objectives || {})
  )))];
  if (results.some((payload) => (
    Number.isFinite(Number(payload?.result?.hypervolume))
  ))) {
    keys.push("hypervolume");
  }
  return keys;
}

function hasModelTestMetric(payload, key) {
  const value = modelTestMetricValue(payload, key);
  return value !== undefined && value !== null;
}

function renderBatchComparison(results, label) {
  elements.batchTestComparison.classList.remove("hidden");
  elements.batchTestComparison.replaceChildren();
  const heading = document.createElement("h4");
  heading.textContent = `${label} 多方法多数据集对比`;
  elements.batchTestComparison.append(heading);

  const methodSet = [...new Set(results.map((payload) => (
    payload.result?.method || payload.method || "方法"
  )))];
  const datasetSet = [...new Set(results.map((payload) => (
    payload.dataset_id || payload.result?.instance_name || ""
  )))];
  const objectiveKeys = modelTestMetricKeys(results);
  const objectiveLabels = MODEL_METRIC_LABELS;

  const cellText = (payload, reducer) => {
    return objectiveKeys.map((key) => {
      const values = datasetSet
        .map((dataset) => {
          const item = results.find((entry) => (
            entry.dataset_id === dataset
            && (entry.result?.method || entry.method)
              === (payload?.result?.method || payload?.method)
          ));
          const value = modelTestMetricValue(item, key);
          return Number.isFinite(Number(value)) ? Number(value) : null;
        })
        .filter((value) => value !== null);
      if (values.length === 0 && !hasModelTestMetric(payload, key)) {
        return null;
      }
      const value = reducer(
        values,
        Number(modelTestMetricValue(payload, key)),
      );
      return `${objectiveLabels[key] || key}: ${
        Number.isFinite(Number(value))
          ? Number(value).toFixed(key === "hypervolume" ? 4 : 1)
          : "--"
      }`;
    }).filter(Boolean);
  };

  const tableWrap = document.createElement("div");
  tableWrap.className = "batch-table-scroll";
  const table = document.createElement("table");
  table.className = "batch-comparison-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const firstHead = document.createElement("th");
  firstHead.textContent = "Instance";
  headRow.append(firstHead);
  for (const method of methodSet) {
    const th = document.createElement("th");
    appendModelTestMethodLabel(th, method);
    headRow.append(th);
  }
  thead.append(headRow);
  table.append(thead);

  const tbody = document.createElement("tbody");
  for (const dataset of datasetSet) {
    const row = document.createElement("tr");
    const datasetCell = document.createElement("td");
    datasetCell.textContent = dataset;
    row.append(datasetCell);
    for (const method of methodSet) {
      const payload = results.find((item) => (
        item.dataset_id === dataset
        && (item.result?.method || item.method) === method
      ));
      const cell = document.createElement("td");
      markOurMethodElement(cell, method);
      const lines = objectiveKeys.map((key) => {
        const value = modelTestMetricValue(payload, key);
        const displayValue = (
          key === "hypervolume"
          && Number.isFinite(Number(value))
        ) ? Number(value).toFixed(4) : value;
        return `${objectiveLabels[key] || key}: ${
          displayValue === undefined ? "--" : displayValue
        }`;
      });
      cell.innerHTML = lines.map(escapeHtml).join("<br>");
      row.append(cell);
    }
    tbody.append(row);
  }

  for (const [labelText, reducer] of [
    ["平均值", (values) => values.reduce((a, b) => a + b, 0) / values.length],
    [
      "标准差",
      (values) => {
        if (values.length < 2) return NaN;
        const avg = values.reduce((a, b) => a + b, 0) / values.length;
        return Math.sqrt(
          values.reduce((sum, value) => sum + (value - avg) ** 2, 0)
          / (values.length - 1)
        );
      },
    ],
  ]) {
    const row = document.createElement("tr");
    const labelCell = document.createElement("td");
    labelCell.textContent = labelText;
    row.append(labelCell);
    for (const method of methodSet) {
      const payload = results.find((item) => (
        (item.result?.method || item.method) === method
      ));
      const cell = document.createElement("td");
      markOurMethodElement(cell, method);
      cell.innerHTML = cellText(payload, reducer).map(escapeHtml).join("<br>");
      row.append(cell);
    }
    tbody.append(row);
  }
  table.append(tbody);
  tableWrap.append(table);
  elements.batchTestComparison.append(tableWrap);

  if (app.batchComparisonCharts.length > 0) {
    for (const chart of app.batchComparisonCharts) {
      chart.dispose();
    }
    app.batchComparisonCharts = [];
  }
  for (const objective of objectiveKeys) {
    const chartSection = document.createElement("section");
    chartSection.className = "batch-objective-chart-section";
    const chartTitle = document.createElement("h5");
    chartTitle.textContent = `${objectiveLabels[objective] || objective} 对比图`;
    const chartContainer = document.createElement("div");
    chartContainer.className = "batch-test-chart";
    chartSection.append(chartTitle, chartContainer);
    elements.batchTestComparison.append(chartSection);
    renderBatchComparisonChart(
      results,
      methodSet,
      datasetSet,
      chartContainer,
      objective,
    );
  }

  const groupList = document.createElement("div");
  groupList.className = "batch-test-group-list";
  for (const payload of results) {
    const result = payload.result || {};
    const method = result.method || payload.method || "方法";
    const dataset = payload.dataset_id || result.instance_name || "";
    const makespan = result.objectives?.makespan ?? "--";
    const hypervolume = Number(result.hypervolume);
    const runsRequested = Number(result.runs_requested);
    const runsCompleted = Number(result.runs_completed);
    const groupButton = document.createElement("button");
    groupButton.type = "button";
    groupButton.className = "batch-test-group-button";
    markOurMethodElement(groupButton, method);
    const groupMethod = document.createElement("span");
    groupMethod.className = "batch-test-group-method";
    appendModelTestMethodLabel(groupMethod, method);
    const groupStats = document.createElement("span");
    groupStats.className = "batch-test-group-stats";
    groupStats.textContent =
      `${dataset} · Makespan ${makespan}`
      + (Number.isFinite(hypervolume)
        ? ` · HV ${hypervolume.toFixed(4)}`
        : "")
      + (
        Number.isFinite(runsRequested) && Number.isFinite(runsCompleted)
          ? ` · 运行 ${runsCompleted}/${runsRequested}`
          : ""
      );
    groupButton.append(groupMethod, groupStats);
    groupButton.addEventListener("click", () => {
      renderBatchGroupDetail(payload);
    });
    groupList.append(groupButton);
  }
  elements.batchTestComparison.append(groupList);

  const groupDetail = document.createElement("div");
  groupDetail.id = "batch-test-group-detail";
  groupDetail.className = "batch-test-group-detail hidden";
  elements.batchTestComparison.append(groupDetail);
}

function renderBatchGroupDetail(payload) {
  const result = payload.result || {};
  const method = result.method || payload.method || "方法";
  const dataset = payload.dataset_id || result.instance_name || "";
  const detail = document.querySelector("#batch-test-group-detail");
  if (!detail) {
    return;
  }
  detail.classList.remove("hidden");
  markOurMethodElement(detail, method);
  detail.replaceChildren();
  const heading = document.createElement("h4");
  appendModelTestMethodLabel(heading, method);
  const headingDataset = document.createElement("span");
  headingDataset.className = "batch-test-detail-context";
  headingDataset.textContent = ` / ${dataset}`;
  heading.append(headingDataset);
  const objectiveList = document.createElement("div");
  objectiveList.className = "batch-test-objective-list";
  const objectiveLabels = {
    makespan: "最大完工时间",
    energy: "总能耗",
    penalty: "交付成本",
    delivery_cost: "交付成本",
    total_energy: "能源开销",
    combined_objective: "多目标综合成本",
    energy_consumption: "能源开销",
    earliness_tardiness_cost: "交付成本",
    hypervolume: "HV",
  };
  const metricEntries = Object.entries(result.objectives || {});
  if (Number.isFinite(Number(result.hypervolume))) {
    metricEntries.push([
      "hypervolume",
      Number(result.hypervolume).toFixed(4),
    ]);
  }
  if (
    Number.isFinite(Number(result.runs_requested))
    && Number.isFinite(Number(result.runs_completed))
  ) {
    metricEntries.push([
      "运行次数",
      `${Number(result.runs_completed)}/${Number(result.runs_requested)}`,
    ]);
  }
  for (const [key, value] of metricEntries) {
    const item = document.createElement("div");
    item.className = "batch-test-objective-item";
    const label = document.createElement("span");
    label.textContent = objectiveLabels[key] || key;
    const number = document.createElement("strong");
    number.textContent = String(value);
    item.append(label, number);
    objectiveList.append(item);
  }
  detail.append(heading, objectiveList);
  const scheduleData = Array.isArray(result.schedule)
    ? result.schedule
    : result.schedule?.operations
      || result.schedule?.schedule
      || [];
  if (scheduleData.length > 0) {
    renderHlsGantt(scheduleData, {
      title: `${modelTestMethodDisplayName(method)} 调度甘特图`,
      subtitle: `${dataset} · 按机器展示工序开始与结束时间`,
      ourMethod: isOurModelTestMethod(method),
    });
    window.requestAnimationFrame(() => {
      elements.hlsGanttSection.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    });
  } else {
    const empty = document.createElement("div");
    empty.className = "batch-test-group-body";
    empty.textContent = "该组结果未返回甘特图工序数据。";
    detail.append(empty);
  }
}

function renderBatchObjectiveBlock(results, methodSet, datasetSet, objective) {
  const objectiveLabels = {
    makespan: "最大完工时间",
    energy: "总能耗",
    penalty: "交付成本",
    combined_objective: "多目标综合成本",
  };
  const section = document.createElement("section");
  section.className = "batch-objective-section";
  const title = document.createElement("h5");
  title.textContent = objectiveLabels[objective] || objective;
  section.append(title);

  const tableWrap = document.createElement("div");
  tableWrap.className = "batch-table-scroll";
  const table = document.createElement("table");
  table.className = "batch-comparison-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const firstHead = document.createElement("th");
  firstHead.textContent = "Instance";
  headRow.append(firstHead);
  for (const method of methodSet) {
    const th = document.createElement("th");
    appendModelTestMethodLabel(th, method);
    headRow.append(th);
  }
  thead.append(headRow);
  table.append(thead);

  const tbody = document.createElement("tbody");
  for (const dataset of datasetSet) {
    const row = document.createElement("tr");
    const datasetCell = document.createElement("td");
    datasetCell.textContent = dataset;
    row.append(datasetCell);
    for (const method of methodSet) {
      const payload = results.find((item) => (
        item.dataset_id === dataset
        && (item.result?.method || item.method) === method
      ));
      const value = modelTestMetricValue(payload, objective) ?? "--";
      const cell = document.createElement("td");
      markOurMethodElement(cell, method);
      cell.textContent = String(value);
      row.append(cell);
    }
    tbody.append(row);
  }

  const avgRow = document.createElement("tr");
  const avgLabel = document.createElement("td");
  avgLabel.textContent = "平均值";
  avgRow.append(avgLabel);
  for (const method of methodSet) {
    const values = datasetSet
      .map((dataset) => {
        const payload = results.find((item) => (
          item.dataset_id === dataset
          && (item.result?.method || item.method) === method
        ));
        const value = modelTestMetricValue(payload, objective);
        return Number.isFinite(Number(value)) ? Number(value) : null;
      })
      .filter((value) => value !== null);
    const cell = document.createElement("td");
    markOurMethodElement(cell, method);
    cell.textContent = values.length
      ? (values.reduce((a, b) => a + b, 0) / values.length).toFixed(1)
      : "--";
    avgRow.append(cell);
  }
  tbody.append(avgRow);

  const stdRow = document.createElement("tr");
  const stdLabel = document.createElement("td");
  stdLabel.textContent = "标准差";
  stdRow.append(stdLabel);
  for (const method of methodSet) {
    const values = datasetSet
      .map((dataset) => {
        const payload = results.find((item) => (
          item.dataset_id === dataset
          && (item.result?.method || item.method) === method
        ));
        const value = modelTestMetricValue(payload, objective);
        return Number.isFinite(Number(value)) ? Number(value) : null;
      })
      .filter((value) => value !== null);
    const cell = document.createElement("td");
    markOurMethodElement(cell, method);
    if (values.length > 1) {
      const avg = values.reduce((a, b) => a + b, 0) / values.length;
      const variance = values.reduce(
        (sum, value) => sum + (value - avg) ** 2,
        0,
      ) / (values.length - 1);
      cell.textContent = Math.sqrt(variance).toFixed(1);
    } else {
      cell.textContent = "--";
    }
    stdRow.append(cell);
  }
  tbody.append(stdRow);
  table.append(tbody);
  tableWrap.append(table);
  section.append(tableWrap);

  const chartContainer = document.createElement("div");
  chartContainer.className = "batch-test-chart";
  section.append(chartContainer);
  elements.batchTestComparison.append(section);
  renderBatchComparisonChart(
    results,
    methodSet,
    datasetSet,
    chartContainer,
    objective,
  );
}

function modelTestMethodAxis(methodSet, fontSize) {
  const methodsByLabel = new Map(
    methodSet.map((method) => [
      modelTestMethodDisplayName(method),
      method,
    ]),
  );
  return {
    type: "category",
    data: [...methodsByLabel.keys()],
    axisLabel: {
      interval: 0,
      rotate: 0,
      color: "#355563",
      fontSize: (fontSize * MODEL_TEST_CHART_FONT_SCALE),
      fontWeight: 600,
      formatter: (label) => (
        isOurModelTestMethod(methodsByLabel.get(label))
          ? `{ourMethod|${label}}\n{ourMethodBadge|${OUR_MODEL_TEST_METHOD_BADGE}}`
          : label
      ),
      rich: {
        ourMethod: {
          color: "#a96500",
          fontSize: (fontSize * MODEL_TEST_CHART_FONT_SCALE),
          fontWeight: 800,
          lineHeight: (fontSize * MODEL_TEST_CHART_FONT_SCALE * 1.35),
          align: "center",
        },
        ourMethodBadge: {
          color: "#ffffff",
          backgroundColor: "#a96500",
          borderRadius: 5,
          padding: [3, 6],
          fontSize: (fontSize * MODEL_TEST_CHART_FONT_SCALE * 0.76),
          fontWeight: 800,
          lineHeight: (fontSize * MODEL_TEST_CHART_FONT_SCALE),
          align: "center",
        },
      },
    },
  };
}

function modelTestMethodChartValue(method, value) {
  if (!isOurModelTestMethod(method) || !Number.isFinite(Number(value))) {
    return value;
  }
  return {
    value: Number(value),
    symbolSize: 12,
    itemStyle: {
      borderColor: "#a96500",
      borderWidth: 3,
      shadowBlur: 10,
      shadowColor: "rgba(169, 101, 0, 0.32)",
    },
  };
}

function renderCombinedObjectiveChart(
  results,
  methodSet,
  datasetSet,
  objectiveKeys,
  objectiveLabels,
  container,
) {
  if (!window.echarts) {
    return;
  }
  const chart = window.echarts.init(container);
  app.batchComparisonCharts.push(chart);
  const yAxes = objectiveKeys.map((key, index) => ({
    type: "value",
    name: objectiveLabels[key] || key,
    position: index === 0 ? "left" : "right",
    offset: index > 1 ? 60 * (index - 1) : 0,
    axisLabel: { color: "#5f7781" },
    splitLine: index === 0
      ? { lineStyle: { color: "rgba(120,178,194,0.10)" } }
      : { show: false },
  }));
  const series = objectiveKeys.map((key, index) => ({
    name: objectiveLabels[key] || key,
    type: index === 0 ? "bar" : "line",
    yAxisIndex: index,
    smooth: index > 0,
    symbolSize: 7,
    data: methodSet.map((method) => {
      const values = datasetSet
        .map((dataset) => {
          const payload = results.find((item) => (
            item.dataset_id === dataset
            && (item.result?.method || item.method) === method
          ));
          const value = modelTestMetricValue(payload, key);
          return Number.isFinite(Number(value)) ? Number(value) : null;
        })
        .filter((value) => value !== null);
      const value = values.length
        ? values.reduce((a, b) => a + b, 0) / values.length
        : null;
      return modelTestMethodChartValue(method, value);
    }),
  }));
  chart.setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: {
      textStyle: { color: "#355563" },
      top: 0,
    },
    grid: { left: 58, right: 70, top: 48, bottom: 76 },
    xAxis: modelTestMethodAxis(methodSet, 9),
    yAxis: yAxes,
    series,
  });
  window.requestAnimationFrame(() => chart.resize());
}

function renderBatchComparisonChart(results, methodSet, datasetSet, container, objective) {
  if (!window.echarts) {
    return;
  }
  const chart = window.echarts.init(container);
  app.batchComparisonCharts.push(chart);
  const series = datasetSet.map((dataset) => ({
    name: dataset,
    type: "bar",
    data: methodSet.map((method) => {
      const payload = results.find((item) => (
        item.dataset_id === dataset
        && (item.result?.method || item.method) === method
      ));
      const value = modelTestMetricValue(payload, objective);
      return modelTestMethodChartValue(method, value);
    }),
  }));
  const averageData = methodSet.map((method) => {
    const values = datasetSet
      .map((dataset) => {
        const payload = results.find((item) => (
          item.dataset_id === dataset
          && (item.result?.method || item.method) === method
        ));
        const value = modelTestMetricValue(payload, objective);
        return Number.isFinite(Number(value)) ? Number(value) : null;
      })
      .filter((value) => value !== null);
    return values.length
      ? values.reduce((a, b) => a + b, 0) / values.length
      : null;
  });
  series.push({
    name: "平均值",
    type: "line",
    smooth: true,
    symbolSize: 9,
    lineStyle: { width: 3, color: "#ffcf6e" },
    itemStyle: { color: "#ffcf6e" },
    data: averageData,
  });
  chart.setOption({
    backgroundColor: "transparent",
    tooltip: {
      trigger: "axis",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
    },
    legend: {
      textStyle: {
        color: "#355563",
        fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      top: 0,
      type: "scroll",
    },
    grid: { left: 62, right: 22, top: 56, bottom: 82 },
    xAxis: modelTestMethodAxis(methodSet, 9),
    yAxis: {
      type: "value",
      name: MODEL_METRIC_LABELS[objective] || objective,
      nameTextStyle: {
        color: "#355563",
        fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisLabel: {
        color: "#355563",
        fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      splitLine: { lineStyle: { color: "rgba(120,178,194,0.10)" } },
    },
    series,
  });
  chart.resize();
  window.requestAnimationFrame(() => {
    elements.localInferenceVisualization.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
    chart.resize();
  });
}

function showHlsModelResult(payload) {
  const result = payload.result || {};
  const objectives = result.objectives || {};
  const runtimeSeconds = Number(result.runtime_seconds);
  renderModelTestSummary([
    modelTestMethodSummaryItem("测试方法", "hls"),
    { label: "优化目标 · Makespan", value: String(objectives.makespan ?? "--") },
    {
      label: "求解耗时",
      value: Number.isFinite(runtimeSeconds)
        ? `${Math.round(runtimeSeconds)} 秒`
        : "--",
    },
    { label: "作业数", value: String(result.n_jobs ?? "--") },
    { label: "机器数", value: String(result.n_machines ?? "--") },
    { label: "工序数", value: String(result.n_operations ?? "--") },
    { label: "方案可行", value: result.feasible ? "是" : "否" },
  ]);
  renderHlsGantt(result.schedule || [], {
    title: "HLS 调度甘特图",
    subtitle: "按机器展示工序开始与结束时间",
    ourMethod: true,
  });
  showModelTestResult(payload);
  elements.modelTestRawDetails.open = false;
}

function showLnsModelResult(payload) {
  const result = payload.result || {};
  const objectives = result.objectives || {};
  const schedule = result.schedule || [];
  const runtimeSeconds = Number(result.runtime_seconds);
  const hypervolume = Number(result.hypervolume);
  renderModelTestSummary([
    modelTestMethodSummaryItem("测试方法", "lns"),
    {
      label: "优化后 Makespan",
      value: String(objectives.makespan ?? "--"),
    },
    {
      label: "优化后总能耗",
      value: String(objectives.energy ?? "--"),
    },
    {
      label: "优化后交付成本",
      value: String(
        result.delivery_cost ?? objectives.penalty ?? "--"
      ),
    },
    {
      label: "HV",
      value: Number.isFinite(hypervolume)
        ? hypervolume.toFixed(4)
        : "--",
    },
    {
      label: "计算时间",
      value: Number.isFinite(runtimeSeconds)
        ? `${Math.round(runtimeSeconds)} 秒`
        : "--",
    },
  ]);
  renderHlsGantt(schedule, {
    title: "LNS 调度甘特图",
    subtitle: "彩色条为加工，橙黄色条为跨机运输；时间包含运输开销",
    ourMethod: true,
  });
  showModelTestResult(payload);
  elements.modelTestRawDetails.open = false;
}

function showConstructionModelResult(payload) {
  const result = payload.result || payload;
  const objectives = result.objectives || {};
  const schedule = result.schedule || {};
  const processName = (
    result.request?.process_id
    && app.datasetCatalog
      .find((dataset) => dataset.id === result.dataset_id)
      ?.processes
      ?.find(
        (process) => (
          Number(process.id) === Number(result.request.process_id)
        ),
      )?.name
  ) || `工艺${result.process_id || result.request?.process_id || 1}`;
  renderModelTestSummary([
    modelTestMethodSummaryItem("对比方法", result.method),
    {
      label: "Makespan",
      value: String(objectives.makespan ?? "--"),
    },
    {
      label: "交付成本",
      value: String(objectives.delivery_cost ?? "--"),
    },
    {
      label: "总能耗",
      value: String(objectives.total_energy ?? "--"),
    },
    {
      label: "作业 / 机器 / 工序",
      value: `${schedule.job_count ?? "--"} / `
        + `${schedule.machine_count ?? "--"} / `
        + `${schedule.operation_count ?? "--"}`,
    },
  ]);
  renderHlsGantt(schedule.operations || [], {
    title: `${
      constructionMethodDisplayName(result.method) || "对比方法"
    } 调度甘特图`,
    subtitle: `${processName} · 彩色条为加工，橙黄色条为跨机运输`,
    ourMethod: isOurModelTestMethod(result.method),
  });
  showModelTestResult(displayModelTestMethodName(payload));
  elements.modelTestRawDetails.open = false;
}

function updateKnowledgeGraphFrame() {
  void renderKnowledgeGraph();
}

async function renderKnowledgeGraph() {
  const process = app.processCatalog.find(
    (item) => Number(item.id) === Number(app.activeProcessId),
  ) || app.processCatalog[0];
  const processId = process?.id ?? app.activeProcessId ?? 1;
  const requestId = ++app.knowledgeGraphRequestId;
  app.knowledgeGraphFilter = "all";
  app.knowledgeGraphSearchQuery = "";
  app.knowledgeGraphSelectedNodeId = null;
  elements.knowledgeGraphSearch.value = "";
  elements.knowledgeGraphSearchClear.classList.add("hidden");
  elements.knowledgeGraphCanvas.replaceChildren();
  const loading = document.createElement("div");
  loading.className = "empty-state";
  loading.textContent = "正在加载知识图谱...";
  elements.knowledgeGraphCanvas.append(loading);
  showKnowledgeGraphLoadingDetail();

  try {
    const response = await fetch(
      `/api/knowledge-graph/graph?process=${encodeURIComponent(processId)}`,
      { cache: "no-store" },
    );
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    if (requestId !== app.knowledgeGraphRequestId) {
      return;
    }
    if (!Array.isArray(data.nodes) || data.nodes.length === 0) {
      throw new Error("知识图谱数据为空");
    }
    app.knowledgeGraphData = data;
    syncKnowledgeGraphChrome(data);
    renderKnowledgeGraphCurrentView();
  } catch (error) {
    if (requestId !== app.knowledgeGraphRequestId) {
      return;
    }
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = `知识图谱加载失败：${error.message}`;
    elements.knowledgeGraphCanvas.replaceChildren(empty);
  }
}

function renderKnowledgeGraphCurrentView() {
  if (!app.knowledgeGraphData) {
    return;
  }
  const data = filterKnowledgeGraphData(
    app.knowledgeGraphData,
    app.knowledgeGraphFilter,
  );
  app.knowledgeGraphVisibleData = data;
  app.knowledgeGraphSelectedNodeId = null;
  if (window.echarts) {
    renderKnowledgeGraphWithECharts(data);
  } else {
    if (app.knowledgeGraphChart) {
      app.knowledgeGraphChart.dispose();
      app.knowledgeGraphChart = null;
    }
    elements.knowledgeGraphCanvas.replaceChildren(
      buildKnowledgeGraphSvg(data),
    );
  }
  showKnowledgeGraphOverview(app.knowledgeGraphData);
  elements.knowledgeGraphMatchStatus.textContent =
    "拖拽节点 · 滚轮缩放 · 点击查看详情";
  if (app.knowledgeGraphSearchQuery) {
    applyKnowledgeGraphSearch();
  }
}

function syncKnowledgeGraphChrome(data) {
  const statistics = data.statistics || {};
  const severityDistribution = statistics.severityDistribution || {};
  const processName = data.process?.name || "制造异常";
  elements.knowledgeGraphTitle.textContent = `${processName}异常知识图谱`;
  elements.knowledgeGraphDescription.textContent = (
    data.process?.description
    || "汇总工艺异常案例、严重等级、业务域和来源关系"
  );
  elements.knowledgeGraphSummary.textContent = [
    `${statistics.nodeCount ?? data.nodes.length} 个节点`,
    `${statistics.edgeCount ?? data.edges.length} 条关系`,
    (
      statistics.averageRiskPriorityNumber == null
        ? "平均风险值 --"
        : `平均风险值 ${statistics.averageRiskPriorityNumber}`
    ),
  ].join(" · ");
  elements.knowledgeGraphCaseCount.textContent =
    String(statistics.caseCount ?? 0);
  elements.knowledgeGraphHighSeverityCount.textContent =
    String(statistics.highSeverityCaseCount ?? 0);
  elements.knowledgeGraphSourceCount.textContent =
    String(statistics.sourceCount ?? 0);
  elements.knowledgeGraphEdgeCount.textContent =
    String(statistics.edgeCount ?? data.edges.length);

  const severityElements = {
    L1: elements.knowledgeGraphL1Count,
    L2: elements.knowledgeGraphL2Count,
    L3: elements.knowledgeGraphL3Count,
    L4: elements.knowledgeGraphL4Count,
  };
  for (const [severity, element] of Object.entries(severityElements)) {
    const count = Number(severityDistribution[severity] || 0);
    element.textContent = String(count);
    const button = elements.knowledgeGraphSeverityFilter.querySelector(
      `[data-severity="${severity}"]`,
    );
    if (button) {
      button.disabled = count === 0;
    }
  }
  const allButton = elements.knowledgeGraphSeverityFilter.querySelector(
    '[data-severity="all"]',
  );
  if (allButton) {
    allButton.disabled = false;
  }
  syncKnowledgeGraphSeverityButtons();

  const guideProcess = data.process?.name || "冲压";
  elements.knowledgeGraphGuideLink.href = (
    `/knowledge-graph/guide?process=${encodeURIComponent(guideProcess)}`
  );

  const legendItems = [
    ["#20c9c2", "工艺"],
    [
      "conic-gradient(#36d6c1, #f4c95d, #ff7d5c, #e86fb0)",
      "异常案例（按等级）",
    ],
    ["#5bc6ff", "严重等级"],
    ["#8e9ee8", "业务域"],
    ["#b78de8", "来源"],
  ];
  elements.knowledgeGraphLegend.replaceChildren();
  for (const [color, label] of legendItems) {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = color;
    item.append(swatch, document.createTextNode(label));
    elements.knowledgeGraphLegend.append(item);
  }
}

function syncKnowledgeGraphSeverityButtons() {
  for (const button of elements.knowledgeGraphSeverityFilter.querySelectorAll(
    "button[data-severity]",
  )) {
    const active = button.dataset.severity === app.knowledgeGraphFilter;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

function filterKnowledgeGraphData(data, severity) {
  if (severity === "all") {
    return data;
  }
  const caseNodes = data.nodes.filter(
    (node) => node.type === "case" && node.severityGrade === severity,
  );
  const caseIds = new Set(caseNodes.map((node) => node.id));
  const keptIds = new Set(
    data.nodes
      .filter(
        (node) => (
          node.type === "process"
          || (node.type === "severity" && node.severityGrade === severity)
          || caseIds.has(node.id)
        ),
      )
      .map((node) => node.id),
  );
  for (const edge of data.edges) {
    if (!caseIds.has(edge.source)) {
      continue;
    }
    const target = data.nodes.find((node) => node.id === edge.target);
    if (target && target.type !== "severity") {
      keptIds.add(target.id);
    }
  }
  return {
    ...data,
    nodes: data.nodes.filter((node) => keptIds.has(node.id)),
    edges: data.edges.filter(
      (edge) => keptIds.has(edge.source) && keptIds.has(edge.target),
    ),
  };
}

function setKnowledgeGraphSeverityFilter(severity) {
  if (!["all", "L1", "L2", "L3", "L4"].includes(severity)) {
    return;
  }
  app.knowledgeGraphFilter = severity;
  syncKnowledgeGraphSeverityButtons();
  renderKnowledgeGraphCurrentView();
}

function renderKnowledgeGraphWithECharts(data) {
  if (app.knowledgeGraphChart) {
    app.knowledgeGraphChart.dispose();
    app.knowledgeGraphChart = null;
  }
  elements.knowledgeGraphCanvas.replaceChildren();

  const typeColors = {
    process: "#20c9c2",
    severity: "#5bc6ff",
    domain: "#8e9ee8",
    source: "#b78de8",
  };
  const categories = [
    { name: "工艺", itemStyle: { color: typeColors.process } },
    { name: "案例", itemStyle: { color: "#3d9c93" } },
    { name: "严重等级", itemStyle: { color: typeColors.severity } },
    { name: "业务域", itemStyle: { color: typeColors.domain } },
    { name: "来源", itemStyle: { color: typeColors.source } },
  ];
  const categoryIndex = {
    process: 0,
    case: 1,
    severity: 2,
    domain: 3,
    source: 4,
  };
  const nodeLookup = new Map(data.nodes.map((node) => [node.id, node]));

  const nodes = data.nodes.map((node) => {
    const color = knowledgeGraphNodeColor(node);
    const riskValue = Number(node.data?.riskPriorityNumber);
    const symbolSize = node.type === "process"
      ? 50
      : node.type === "case"
        ? 17 + Math.max(0, Math.min(riskValue || 0, 20)) * 0.48
        : node.type === "severity"
          ? 33
          : 26;
    return {
      id: node.id,
      name: node.label,
      displayName: knowledgeGraphDisplayLabel(node),
      category: categoryIndex[node.type] ?? 0,
      symbol: node.type === "case"
        ? "circle"
        : node.type === "severity"
          ? "diamond"
          : "roundRect",
      symbolSize,
      itemStyle: {
        color,
        borderColor: "rgba(255,255,255,0.72)",
        borderWidth: node.type === "process" ? 1.8 : 1.1,
        shadowBlur: node.type === "process" ? 22 : 9,
        shadowColor: `${color}55`,
      },
      value: node.data?.caseCount ?? node.data?.grade ?? node.label,
      raw: node,
    };
  });
  const relationColors = {
    hasCase: "#3f9f98",
    hasSeverity: "#648da8",
    belongsToDomain: "#6876ab",
    hasSource: "#8165a4",
  };
  const edges = data.edges.map((edge, index) => {
    const targetNode = nodeLookup.get(edge.target);
    return {
      id: `${edge.source}-${edge.target}-${index}`,
      source: edge.source,
      target: edge.target,
      relation: edge.relation,
      sourceName: nodeLookup.get(edge.source)?.label || edge.source,
      targetName: nodeLookup.get(edge.target)?.label || edge.target,
      lineStyle: {
        color: edge.relation === "hasSeverity"
          ? knowledgeGraphNodeColor(targetNode)
          : relationColors[edge.relation] || "#5d8998",
        opacity: edge.relation === "hasCase" ? 0.58 : 0.36,
        width: edge.relation === "hasCase" ? 1.3 : 0.9,
        curveness: edge.relation === "hasCase" ? 0.08 : 0.16,
      },
      raw: edge,
    };
  });

  const chart = window.echarts.init(elements.knowledgeGraphCanvas);
  app.knowledgeGraphChart = chart;
  chart.setOption({
    animationDuration: 600,
    tooltip: {
      backgroundColor: "rgba(255, 255, 255, 0.98)",
      borderColor: "rgba(8, 127, 140, 0.28)",
      borderWidth: 1,
      confine: true,
      maxWidth: 420,
      textStyle: { color: "#17313d" },
      extraCssText: (
        "border-radius:10px;"
        + "box-shadow:0 10px 28px rgba(0,0,0,.28);"
        + "white-space:normal;"
        + "overflow-wrap:anywhere;"
        + "word-break:break-word;"
      ),
      formatter(params) {
        if (params.dataType === "edge" && params.data?.raw) {
          return knowledgeGraphEdgeTooltipHtml(params.data.raw);
        }
        if (params.dataType === "node" && params.data?.raw) {
          return knowledgeGraphTooltipHtml(params.data.raw);
        }
        return params.name || "";
      },
    },
    series: [
      {
        type: "graph",
        layout: "force",
        roam: true,
        draggable: true,
        selectedMode: "single",
        categories,
        data: nodes,
        links: edges,
        top: 52,
        bottom: 55,
        left: 62,
        right: 62,
        zoom: knowledgeGraphZoom(),
        scaleLimit: { min: 0.18, max: 6 },
        edgeSymbol: ["none", "arrow"],
        edgeSymbolSize: 6,
        force: {
          initLayout: "circular",
          repulsion: 680,
          edgeLength: [88, 155],
          gravity: 0.13,
          friction: 0.20,
          layoutAnimation: true,
        },
        label: {
          show: true,
          position: "right",
          distance: 6,
          color: "#17313d",
          fontSize: (10 * CHART_FONT_SCALE),
          fontWeight: 700,
          backgroundColor: "rgba(255,255,255,0.88)",
          borderRadius: 4,
          padding: [2, 5],
          formatter: ({ data }) => data.displayName,
        },
        labelLayout: {
          hideOverlap: true,
          moveOverlap: "shiftY",
        },
        emphasis: {
          focus: "adjacency",
          scale: 1.12,
          lineStyle: { width: 2.6, color: "#087f8c", opacity: 0.92 },
          itemStyle: {
            shadowBlur: 20,
            shadowColor: "rgba(76, 227, 210, 0.55)",
          },
        },
        blur: {
          itemStyle: { opacity: 0.22 },
          lineStyle: { opacity: 0.08 },
          label: { opacity: 0.24 },
        },
        lineStyle: {
          color: "#6a8792",
          opacity: 0.4,
          curveness: 0.12,
        },
      },
    ],
  });
  chart.on("click", (params) => {
    if (params.dataType === "node" && params.data?.raw) {
      focusKnowledgeGraphNode(params.data.raw.id);
    }
  });
  chart.resize();
}

function knowledgeGraphDisplayLabel(node, maxLength = 18) {
  const label = String(node?.label || node?.id || "");
  return label.length > maxLength
    ? `${label.slice(0, maxLength - 1)}…`
    : label;
}

function knowledgeGraphNodeColor(node) {
  const severityColors = {
    L1: "#36d6c1",
    L2: "#f4c95d",
    L3: "#ff7d5c",
    L4: "#e86fb0",
  };
  const typeColors = {
    process: "#20c9c2",
    severity: "#5bc6ff",
    domain: "#8e9ee8",
    source: "#b78de8",
  };
  if (node?.type === "case") {
    return severityColors[node.severityGrade] || "#3d9c93";
  }
  if (node?.type === "severity") {
    return severityColors[node.severityGrade] || typeColors.severity;
  }
  return typeColors[node?.type] || "#647682";
}

function knowledgeGraphZoom() {
  const displayScale = Math.max(
    0.25,
    Math.min(3, Number(app.displayPercent) / 100),
  );
  return 0.72 * displayScale;
}

function syncKnowledgeGraphDisplayScale() {
  if (!app.knowledgeGraphChart) {
    return;
  }
  app.knowledgeGraphChart.setOption({
    series: [{ zoom: knowledgeGraphZoom() }],
  });
}

function knowledgeGraphEdgeTooltipHtml(edge) {
  return knowledgeGraphTooltipContent([
      ["关系", edge.relationLabel || edge.relation],
      ["起点", edge.sourceName || edge.source],
      ["终点", edge.targetName || edge.target],
  ]);
}

function knowledgeGraphTooltipHtml(node) {
  const rows = [
    ["类型", knowledgeGraphTypeLabel(node.type)],
    ["名称", node.label],
  ];
  if (node.subLabel && node.subLabel !== node.label) {
    rows.push(["标记", node.subLabel]);
  }
  const data = node.data || {};
  const keys = [
    "caseID",
    "riskPriorityNumber",
    "candidateID",
    "sourceLabel",
    "businessDomain",
    "severityGrade",
    "severityAssessmentBasis",
    "processAssignmentBasis",
    "scenarioBindingCondition",
  ];
  for (const key of keys) {
    if (data[key] !== undefined && data[key] !== null && data[key] !== "") {
      rows.push([knowledgeGraphPropertyLabel(key), String(data[key])]);
    }
  }
  return knowledgeGraphTooltipContent(rows);
}

function knowledgeGraphTooltipContent(rows) {
  return `<div class="knowledge-graph-tooltip-content">${
    rows.map(([label, value]) => (
      '<div class="knowledge-graph-tooltip-row">'
      + `<strong>${escapeHtml(label)}：</strong>`
      + `<span>${escapeHtml(value)}</span>`
      + "</div>"
    )).join("")
  }</div>`;
}

function knowledgeGraphTypeLabel(type) {
  const labels = {
    process: "工艺",
    case: "异常案例",
    severity: "严重等级",
    domain: "业务域",
    source: "异常来源",
  };
  return labels[type] || type;
}

function knowledgeGraphSearchText(node) {
  const values = [
    node.label,
    node.subLabel,
    knowledgeGraphTypeLabel(node.type),
    ...Object.values(node.data || {}).flatMap((value) => (
      Array.isArray(value) ? value : [value]
    )),
  ];
  return values
    .filter((value) => value !== undefined && value !== null)
    .join(" ")
    .toLowerCase();
}

function applyKnowledgeGraphSearch({ selectFirst = false } = {}) {
  if (!app.knowledgeGraphChart || !app.knowledgeGraphVisibleData) {
    return;
  }
  const query = app.knowledgeGraphSearchQuery.trim().toLowerCase();
  clearKnowledgeGraphHighlight();
  if (!query) {
    elements.knowledgeGraphMatchStatus.textContent =
      "拖拽节点 · 滚轮缩放 · 点击查看详情";
    return;
  }
  const matches = app.knowledgeGraphVisibleData.nodes.filter(
    (node) => knowledgeGraphSearchText(node).includes(query),
  );
  if (matches.length === 0) {
    elements.knowledgeGraphMatchStatus.textContent =
      "当前视图中没有匹配节点";
    return;
  }
  const indexes = new Map(
    app.knowledgeGraphVisibleData.nodes.map((node, index) => [node.id, index]),
  );
  for (const node of matches) {
    app.knowledgeGraphChart.dispatchAction({
      type: "highlight",
      seriesIndex: 0,
      dataIndex: indexes.get(node.id),
    });
  }
  elements.knowledgeGraphMatchStatus.textContent =
    `${matches.length} 个节点匹配 · Enter 定位首个结果`;
  if (selectFirst) {
    focusKnowledgeGraphNode(matches[0].id);
  }
}

function handleKnowledgeGraphSearch(event) {
  app.knowledgeGraphSearchQuery = elements.knowledgeGraphSearch.value;
  elements.knowledgeGraphSearchClear.classList.toggle(
    "hidden",
    app.knowledgeGraphSearchQuery.length === 0,
  );
  applyKnowledgeGraphSearch({
    selectFirst: event?.key === "Enter",
  });
}

function clearKnowledgeGraphSearch() {
  app.knowledgeGraphSearchQuery = "";
  elements.knowledgeGraphSearch.value = "";
  elements.knowledgeGraphSearchClear.classList.add("hidden");
  clearKnowledgeGraphHighlight();
  elements.knowledgeGraphMatchStatus.textContent =
    "拖拽节点 · 滚轮缩放 · 点击查看详情";
  if (app.knowledgeGraphData) {
    showKnowledgeGraphOverview(app.knowledgeGraphData);
  }
  elements.knowledgeGraphSearch.focus();
}

function clearKnowledgeGraphHighlight() {
  if (!app.knowledgeGraphChart || !app.knowledgeGraphVisibleData) {
    return;
  }
  for (
    let index = 0;
    index < app.knowledgeGraphVisibleData.nodes.length;
    index += 1
  ) {
    app.knowledgeGraphChart.dispatchAction({
      type: "downplay",
      seriesIndex: 0,
      dataIndex: index,
    });
  }
}

function focusKnowledgeGraphNode(nodeId) {
  if (!app.knowledgeGraphChart || !app.knowledgeGraphVisibleData) {
    return;
  }
  const dataIndex = app.knowledgeGraphVisibleData.nodes.findIndex(
    (node) => node.id === nodeId,
  );
  if (dataIndex < 0) {
    return;
  }
  clearKnowledgeGraphHighlight();
  app.knowledgeGraphChart.dispatchAction({
    type: "highlight",
    seriesIndex: 0,
    dataIndex,
  });
  app.knowledgeGraphChart.dispatchAction({
    type: "focusNodeAdjacency",
    seriesIndex: 0,
    dataIndex,
  });
  app.knowledgeGraphSelectedNodeId = nodeId;
  showKnowledgeGraphNodeDetail(
    app.knowledgeGraphVisibleData.nodes[dataIndex],
  );
}

function showKnowledgeGraphLoadingDetail() {
  elements.knowledgeGraphDetailTitle.textContent = "正在读取知识图谱";
  elements.knowledgeGraphDetailBadge.textContent = "LOADING";
  elements.knowledgeGraphDetailBody.replaceChildren();
  const placeholder = document.createElement("div");
  placeholder.className = "knowledge-graph-detail-placeholder";
  placeholder.textContent = "正在汇总当前工艺的案例与关系数据...";
  elements.knowledgeGraphDetailBody.append(placeholder);
}

function showKnowledgeGraphOverview(data) {
  const statistics = data.statistics || {};
  const distribution = statistics.severityDistribution || {};
  elements.knowledgeGraphDetailTitle.textContent =
    `${data.process?.name || "工艺"}图谱概览`;
  elements.knowledgeGraphDetailBadge.textContent = "OVERVIEW";
  elements.knowledgeGraphDetailBody.replaceChildren();
  appendKnowledgeGraphProperty(
    "图谱说明",
    data.process?.description || "制造异常知识与调度处置依据",
  );
  appendKnowledgeGraphProperty(
    "严重等级分布",
    ["L1", "L2", "L3", "L4"]
      .map((grade) => `${grade} ${distribution[grade] || 0}`)
      .join("  ·  "),
  );
  appendKnowledgeGraphProperty(
    "关系规模",
    `${statistics.nodeCount ?? data.nodes.length} 个节点，`
      + `${statistics.edgeCount ?? data.edges.length} 条关系`,
  );
  appendKnowledgeGraphProperty(
    "风险优先级",
    (
      statistics.maxRiskPriorityNumber == null
        ? "暂无风险值"
        : `平均 ${statistics.averageRiskPriorityNumber ?? "--"}，`
          + `最高 ${statistics.maxRiskPriorityNumber}`
    ),
  );
  const placeholder = document.createElement("div");
  placeholder.className = "knowledge-graph-detail-placeholder";
  placeholder.textContent = (
    "选择画布中的节点可查看案例依据和直接关联；"
    + "使用上方搜索或等级筛选可快速定位异常知识。"
  );
  elements.knowledgeGraphDetailBody.append(placeholder);
}

function appendKnowledgeGraphProperty(labelText, valueText) {
  const property = document.createElement("div");
  property.className = "knowledge-graph-property";
  const label = document.createElement("strong");
  label.textContent = labelText;
  const value = document.createElement("span");
  value.textContent = String(valueText ?? "");
  property.append(label, value);
  elements.knowledgeGraphDetailBody.append(property);
}

function buildKnowledgeGraphSvg(data) {
  const nodeMap = new Map(data.nodes.map((node) => [node.id, node]));
  const cases = data.nodes.filter((node) => node.type === "case");
  const domains = data.nodes.filter((node) => node.type === "domain");
  const sources = data.nodes.filter((node) => node.type === "source");
  const severities = data.nodes.filter((node) => node.type === "severity");
  const processNodes = data.nodes.filter((node) => node.type === "process");

  const width = 1200;
  const height = Math.max(430, cases.length * 31 + 100);
  const positions = new Map();
  const columns = {
    process: 70,
    case: 285,
    severity: 620,
    domain: 825,
    source: 1010,
  };

  const place = (nodes, x, step, startY = 56) => {
    nodes.forEach((node, index) => {
      positions.set(node.id, {
        x,
        y: startY + index * step,
      });
    });
  };

  place(processNodes, columns.process, height / 2, height / 2);
  place(cases, columns.case, 31, 56);
  place(severities, columns.severity, (height - 112) / 3, 56);
  place(
    domains,
    columns.domain,
    domains.length > 1 ? (height - 112) / (domains.length - 1 || 1) : 0,
    height / 2 - (domains.length - 1) * 20,
  );
  place(
    sources,
    columns.source,
    Math.min(28, Math.max(18, (height - 100) / (sources.length || 1))),
    56,
  );

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "制造异常知识图谱");

  const defs = document.createElementNS(
    "http://www.w3.org/2000/svg",
    "defs",
  );
  defs.innerHTML = `
    <marker id="kg-arrow" markerWidth="8" markerHeight="8"
      refX="7" refY="4" orient="auto">
      <path d="M0,0 L8,4 L0,8 Z" fill="#7b94a2"></path>
    </marker>
  `;
  svg.append(defs);

  const edgeLayer = document.createElementNS(
    "http://www.w3.org/2000/svg",
    "g",
  );
  for (const edge of data.edges) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) {
      continue;
    }
    const line = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "line",
    );
    line.setAttribute("x1", source.x + 70);
    line.setAttribute("y1", source.y);
    line.setAttribute("x2", target.x - 14);
    line.setAttribute("y2", target.y);
    line.setAttribute("stroke", "#b5c9d1");
    line.setAttribute("stroke-width", "1.1");
    line.setAttribute("marker-end", "url(#kg-arrow)");
    line.setAttribute("opacity", "0.72");
    edgeLayer.append(line);
  }
  svg.append(edgeLayer);

  const nodeLayer = document.createElementNS(
    "http://www.w3.org/2000/svg",
    "g",
  );
  for (const node of data.nodes) {
    const pos = positions.get(node.id);
    if (!pos) {
      continue;
    }
    const color = node.type === "case" || node.type === "severity"
      ? (node.severityGrade
        ? {
            L1: "#3d9c93",
            L2: "#d99a34",
            L3: "#d2694a",
            L4: "#b84c8a",
          }[node.severityGrade]
        : "#647682")
      : node.type === "process"
        ? "#15796e"
        : node.type === "domain"
          ? "#5d6f9f"
          : "#8a6db0";

    const group = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "g",
    );
    group.setAttribute("class", "kg-node");
    group.style.cursor = "pointer";
    group.addEventListener("click", () => {
      if (app.knowledgeGraphChart) {
        focusKnowledgeGraphNode(node.id);
      } else {
        showKnowledgeGraphNodeDetail(node);
      }
    });

    const shape = document.createElementNS(
      "http://www.w3.org/2000/svg",
      node.type === "case" ? "circle" : "rect",
    );
    if (node.type === "case") {
      shape.setAttribute("cx", pos.x);
      shape.setAttribute("cy", pos.y);
      shape.setAttribute("r", `${8 * UI_FONT_SCALE}`);
    } else {
      shape.setAttribute("x", pos.x - 56 * UI_FONT_SCALE);
      shape.setAttribute("y", pos.y - 14 * UI_FONT_SCALE);
      shape.setAttribute("width", 112 * UI_FONT_SCALE);
      shape.setAttribute("height", 28 * UI_FONT_SCALE);
      shape.setAttribute("rx", 14 * UI_FONT_SCALE);
    }
    shape.setAttribute("fill", color);
    shape.setAttribute("stroke", "#ffffff");
    shape.setAttribute("stroke-width", "2");
    group.append(shape);

    const text = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "text",
    );
    text.setAttribute(
      "x",
      node.type === "case" ? pos.x + 12 : pos.x,
    );
    text.setAttribute(
      "y",
      node.type === "case" ? pos.y + 4 : pos.y + 4,
    );
    text.setAttribute("text-anchor", node.type === "case" ? "start" : "middle");
    text.setAttribute("fill", node.type === "case" ? "#263b46" : "#ffffff");
    text.setAttribute(
      "font-size",
      node.type === "case" ? 11 * UI_FONT_SCALE : 10 * UI_FONT_SCALE,
    );
    text.setAttribute("font-weight", "700");
    text.textContent = node.label;
    group.append(text);

    if (node.subLabel) {
      const sub = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "text",
      );
      sub.setAttribute(
        "x",
        node.type === "case" ? pos.x + 12 : pos.x,
      );
      sub.setAttribute(
        "y",
        node.type === "case" ? pos.y + 15 : pos.y + 17,
      );
      sub.setAttribute(
        "text-anchor",
        node.type === "case" ? "start" : "middle",
      );
      sub.setAttribute("fill", "#647682");
      sub.setAttribute("font-size", 8 * UI_FONT_SCALE);
      sub.textContent = node.subLabel;
      group.append(sub);
    }
    nodeLayer.append(group);
  }
  svg.append(nodeLayer);
  return svg;
}

function showKnowledgeGraphNodeDetail(node) {
  app.knowledgeGraphSelectedNodeId = node.id;
  elements.knowledgeGraphDetailTitle.textContent = node.label;
  elements.knowledgeGraphDetailBadge.textContent = node.severityGrade
    ? `${node.severityGrade} · ${knowledgeGraphTypeLabel(node.type)}`
    : knowledgeGraphTypeLabel(node.type);
  elements.knowledgeGraphDetailBody.replaceChildren();

  const data = node.data || {};
  const propertyOrder = [
    "caseID",
    "name",
    "riskPriorityNumber",
    "candidateID",
    "sourceLabel",
    "businessDomain",
    "displayName",
    "severityGrade",
    "severityAssessmentBasis",
    "severityAssessmentMethod",
    "previousSeverityLevel",
    "processAssignmentKind",
    "processAssignmentBasis",
    "processStages",
    "scenarioBindingCondition",
    "process",
    "processCode",
    "description",
    "caseCount",
    "grade",
    "definition",
    "sourceValue",
  ];
  const seen = new Set();
  for (const key of propertyOrder) {
    const value = data[key];
    if (
      key in data
      && !seen.has(key)
      && value !== undefined
      && value !== null
      && value !== ""
    ) {
      seen.add(key);
      appendKnowledgeGraphProperty(
        knowledgeGraphPropertyLabel(key),
        knowledgeGraphPropertyValue(key, value),
      );
    }
  }
  appendKnowledgeGraphRelatedNodes(node);
}

function knowledgeGraphPropertyValue(key, value) {
  if (Array.isArray(value)) {
    return value.join(" · ");
  }
  if (key === "processAssignmentKind") {
    return {
      DirectProcess: "直接关联工艺",
      IndirectProcess: "间接关联工艺",
    }[value] || String(value);
  }
  if (key === "severityGrade") {
    const severityName = {
      L1: "轻微",
      L2: "一般",
      L3: "严重",
      L4: "重大",
    }[value];
    return severityName ? `${value} · ${severityName}` : String(value);
  }
  if (key === "businessDomain") {
    return {
      EquipmentTooling: "设备与工装",
      QualityMeasurement: "质量与测量",
      UtilityEnvironment: "能源与环境",
    }[value] || String(value);
  }
  return String(value);
}

function appendKnowledgeGraphRelatedNodes(node) {
  const graph = app.knowledgeGraphData;
  if (!graph) {
    return;
  }
  const nodeLookup = new Map(graph.nodes.map((item) => [item.id, item]));
  const related = [];
  for (const edge of graph.edges) {
    let relatedId = null;
    let direction = "";
    if (edge.source === node.id) {
      relatedId = edge.target;
      direction = "→";
    } else if (edge.target === node.id) {
      relatedId = edge.source;
      direction = "←";
    }
    if (!relatedId || !nodeLookup.has(relatedId)) {
      continue;
    }
    related.push({
      node: nodeLookup.get(relatedId),
      relation: edge.relationLabel || edge.relation,
      direction,
    });
  }
  if (related.length === 0) {
    return;
  }
  const section = document.createElement("div");
  section.className = "knowledge-graph-related";
  const heading = document.createElement("div");
  heading.className = "knowledge-graph-related-heading";
  const title = document.createElement("span");
  title.textContent = "直接关联";
  const count = document.createElement("span");
  count.textContent = `${related.length} 个节点`;
  heading.append(title, count);
  section.append(heading);
  for (const item of related.slice(0, 8)) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "knowledge-graph-related-link";
    const label = document.createElement("span");
    label.textContent = (
      `${item.direction} ${knowledgeGraphDisplayLabel(item.node, 22)}`
    );
    const relation = document.createElement("span");
    relation.textContent = item.relation;
    button.append(label, relation);
    button.addEventListener("click", () => {
      focusKnowledgeGraphNode(item.node.id);
    });
    section.append(button);
  }
  if (related.length > 8) {
    const more = document.createElement("div");
    more.className = "knowledge-graph-related-heading";
    more.textContent = `另有 ${related.length - 8} 个关联节点未展开`;
    section.append(more);
  }
  elements.knowledgeGraphDetailBody.append(section);
}

function knowledgeGraphPropertyLabel(key) {
  const labels = {
    caseID: "案例编号",
    name: "名称",
    riskPriorityNumber: "风险优先级",
    candidateID: "候选类别",
    sourceLabel: "来源标签",
    businessDomain: "业务域",
    displayName: "业务域名称",
    severityGrade: "严重等级",
    severityAssessmentBasis: "分级依据",
    severityAssessmentMethod: "分级方法",
    previousSeverityLevel: "原严重等级",
    processAssignmentKind: "工艺关联类型",
    processAssignmentBasis: "工艺关联依据",
    processStages: "工艺阶段",
    scenarioBindingCondition: "调度场景条件",
    process: "工艺",
    processCode: "工艺代码",
    description: "图谱说明",
    caseCount: "案例数",
    grade: "等级",
    definition: "等级定义",
    sourceValue: "来源值",
  };
  return labels[key] || key;
}

function setActivePage(page) {
  const normalized = [
    "monitor",
    "model-test",
    "management-efficiency",
  ].includes(page)
    ? page
    : "monitor";
  app.activePage = normalized;
  const showingModelTest = normalized === "model-test";
  const showingManagement =
    normalized === "management-efficiency";
  elements.monitorPage.classList.toggle("hidden", normalized !== "monitor");
  elements.modelTestPage.classList.toggle("hidden", !showingModelTest);
  elements.managementEfficiencyPage.classList.toggle(
    "hidden",
    !showingManagement,
  );
  elements.topbar.classList.toggle("model-test-mode", showingModelTest);
  elements.topbar.classList.toggle(
    "management-efficiency-mode",
    showingManagement,
  );
  elements.monitorViewButton.classList.toggle(
    "active",
    normalized === "monitor",
  );
  elements.modelTestViewButton.classList.toggle("active", showingModelTest);
  elements.managementEfficiencyViewButton.classList.toggle(
    "active",
    showingManagement,
  );
  elements.monitorViewButton.setAttribute(
    "aria-selected",
    String(normalized === "monitor"),
  );
  elements.modelTestViewButton.setAttribute(
    "aria-selected",
    String(showingModelTest),
  );
  elements.managementEfficiencyViewButton.setAttribute(
    "aria-selected",
    String(showingManagement),
  );
  if (showingManagement) {
    if (elements.anomalyDialog.open) {
      elements.anomalyDialog.close();
    }
    if (elements.cancelJobsDialog.open) {
      elements.cancelJobsDialog.close();
    }
    syncManagementEfficiencyConfig();
    window.requestAnimationFrame(() => {
      resizeManagementGanttCharts();
    });
    return;
  }
  if (showingModelTest) {
    if (elements.anomalyDialog.open) {
      elements.anomalyDialog.close();
    }
    if (elements.cancelJobsDialog.open) {
      elements.cancelJobsDialog.close();
    }
    syncModelTestDatasets();
    window.requestAnimationFrame(() => {
      resizeHlsGanttChart();
      resizeAnomalyTestCharts();
      window.KGPanel?.onModelTestTabChanged?.(app.activeModelTestTab);
    });
    return;
  }
  window.requestAnimationFrame(() => {
    resizeMachineCharts();
    renderMachineDetectionCharts();
    if (app.activeTab === "kg-board") {
      window.KGPanel?.onTabActivated?.(app.activeProcessId);
    }
  });
}

const MANAGEMENT_METHOD_OPTIONS = [
  ["Greedy", "Greedy"],
  ["DRL", "DRL"],
  ["LNS", "LNS"],
  ["HLS", "HLS"],
  ["IAC", "IAC"],
];

function populateManagementDatasetOptions() {
  const availableIds = new Set(
    app.datasetCatalog.map((dataset) => dataset.id)
  );
  app.managementSelectedDatasetIds = new Set(
    [...app.managementSelectedDatasetIds].filter(
      (datasetId) => availableIds.has(datasetId)
    )
  );
  if (app.managementSelectedDatasetIds.size === 0 && app.datasetCatalog.length) {
    const preferredId =
      app.managementConfig?.dataset_id
      || app.datasetCatalog.find((item) => item.is_default)?.id
      || app.datasetCatalog[0].id;
    if (preferredId) {
      app.managementSelectedDatasetIds.add(preferredId);
    }
  }
  updateManagementDatasetSelectionSummary();
}

function updateManagementDatasetSelectionSummary() {
  const selectedDatasets = app.datasetCatalog.filter((dataset) =>
    app.managementSelectedDatasetIds.has(dataset.id)
  );
  elements.managementDatasetSelectionSummary.textContent =
    selectedDatasets.length === 0
      ? "选择一个或多个数据集"
      : selectedDatasets.length <= 2
        ? selectedDatasets
          .map((dataset) => datasetDisplayLabel(dataset))
          .join("、")
        : `已选择 ${selectedDatasets.length} 个数据集`;
  elements.managementDatasetDialogCount.textContent =
    `已选 ${app.managementDraftDatasetIds.size} 项`;
}

function renderManagementDatasetDialogList() {
  const query = elements.managementDatasetSearch.value.trim().toLowerCase();
  elements.managementDatasetsDialogList.replaceChildren();
  const visibleDatasets = app.datasetCatalog.filter((dataset) => {
    const haystack = `${dataset.id} ${dataset.name || ""}`.toLowerCase();
    return !query || haystack.includes(query);
  });
  if (visibleDatasets.length === 0) {
    const empty = document.createElement("div");
    empty.className = "management-dataset-empty";
    empty.textContent = "没有匹配的数据集";
    elements.managementDatasetsDialogList.append(empty);
  }
  for (const dataset of visibleDatasets) {
    const label = document.createElement("label");
    label.className = "management-dataset-option";
    label.title = dataset.id;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = dataset.id;
    checkbox.checked = app.managementDraftDatasetIds.has(dataset.id);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        app.managementDraftDatasetIds.add(dataset.id);
      } else {
        app.managementDraftDatasetIds.delete(dataset.id);
      }
      updateManagementDatasetSelectionSummary();
      updateManagementDatasetSelectAllState(visibleDatasets);
    });
    const copy = document.createElement("span");
    copy.textContent = datasetDisplayLabel(dataset);
    label.append(checkbox, copy);
    elements.managementDatasetsDialogList.append(label);
  }
  updateManagementDatasetSelectAllState(visibleDatasets);
}

function updateManagementDatasetSelectAllState(visibleDatasets) {
  const checkboxes = [
    ...elements.managementDatasetsDialogList.querySelectorAll(
      "input[type='checkbox']"
    ),
  ];
  const selectedVisible = checkboxes.filter(
    (checkbox) => checkbox.checked
  ).length;
  elements.managementDatasetSelectAll.checked =
    checkboxes.length > 0 && selectedVisible === checkboxes.length;
  elements.managementDatasetSelectAll.indeterminate =
    selectedVisible > 0 && selectedVisible < checkboxes.length;
}

function openManagementDatasetsDialog() {
  app.managementDraftDatasetIds = new Set(
    app.managementSelectedDatasetIds
  );
  elements.managementDatasetSearch.value = "";
  renderManagementDatasetDialogList();
  elements.managementDatasetsDialog.showModal();
}

function readManagementComparisonConfig() {
  const orderInsertEnabled =
    elements.managementOrderAnomalyEnabled.checked;
  const equipmentDetectionEnabled =
    app.managementConfig?.scenario?.equipment_anomaly?.enabled !== false;
  const datasetIds = [...app.managementSelectedDatasetIds];
  const configuredHlsIterations = Number(
    app.managementConfig?.method_options?.HLS?.max_iter_count || 1000
  );
  const hlsIterations = Number.isFinite(configuredHlsIterations)
    && configuredHlsIterations >= 1
    ? Math.trunc(configuredHlsIterations)
    : 1000;
  return {
    dataset_id: datasetIds[0] || null,
    dataset_ids: datasetIds,
    seed: 42,
    anomaly_seed: Number(elements.managementAnomalySeed.value || 42),
    test_mode: "event_driven",
    initial_schedule_strategy: "merged",
    max_simulation_time: 5000,
    scenario: {
      order_anomaly: {
        insert_enabled: orderInsertEnabled,
        cancel_enabled: false,
      },
      equipment_anomaly: {
        enabled: equipmentDetectionEnabled,
        use_detection_model_results_for_equipment_anomaly: true,
        prediction_interval:
          app.managementConfig?.scenario?.equipment_anomaly
            ?.prediction_interval || 5,
      },
      material_anomaly: {
        automatic_handling: true,
      },
    },
    random_anomaly: {
      order_event_count_min: Number(
        elements.managementOrderEventCountMin.value || 1
      ),
      order_event_count_max: Number(
        elements.managementOrderEventCountMax.value || 3
      ),
      jobs_per_order_min: Number(
        elements.managementJobsPerOrderMin.value || 1
      ),
      jobs_per_order_max: Number(
        elements.managementJobsPerOrderMax.value || 5
      ),
    },
    closed_loop: {
      initial_scheduling_method: "HLS",
      order_anomaly_method: "HLS",
      equipment_anomaly_method: "HLS",
    },
    method_options: {
      HLS: {
        seed: 42,
        total_time_seconds: 5,
        search_mode: 0.75,
        random_strategy: 0.3,
        max_repeat_count: 100000,
        max_iter_count: hlsIterations,
        population_size: 96,
        tabu_length: 60,
        deterministic_mode: true,
      },
      LNS: {
        seed: 42,
        timeout: 60,
        num_samples: 1,
        max_iters: 5000,
      },
    },
  };
}

function applyManagementConfig(config) {
  if (!config) {
    return;
  }
  app.managementConfig = config;
  const configuredDatasetIds = (
    config.dataset_ids?.length
      ? config.dataset_ids
      : [config.dataset_id]
  ).filter(Boolean);
  if (configuredDatasetIds.length > 0) {
    app.managementSelectedDatasetIds = new Set(configuredDatasetIds);
  }
  const scenario = config.scenario || {};
  const order = scenario.order_anomaly || {};
  const randomAnomaly = config.random_anomaly || {};
  elements.managementInitialScheduleStrategy.value =
    config.initial_schedule_strategy || "merged";
  elements.managementAnomalySeed.value =
    config.anomaly_seed ?? 42;
  elements.managementOrderAnomalyEnabled.checked =
    order.insert_enabled !== false;
  elements.managementOrderEventCountMin.value =
    randomAnomaly.order_event_count_min ?? 1;
  elements.managementOrderEventCountMax.value =
    randomAnomaly.order_event_count_max ?? 3;
  elements.managementJobsPerOrderMin.value =
    randomAnomaly.jobs_per_order_min ?? 1;
  elements.managementJobsPerOrderMax.value =
    randomAnomaly.jobs_per_order_max ?? 5;
  populateManagementDatasetOptions();
  renderClosedLoopMethodSummary(config.closed_loop || {});
}

async function syncManagementEfficiencyConfig() {
  populateManagementDatasetOptions();
  if (app.managementConfig) {
    applyManagementConfig(app.managementConfig);
    return;
  }
  try {
    const response = await fetch("/api/management-efficiency/config");
    const config = await response.json();
    if (!response.ok) {
      throw new Error(config.error || `HTTP ${response.status}`);
    }
    app.managementConfig = config;
    applyManagementConfig(config);
  } catch (error) {
    setManagementEfficiencyStatus("配置读取失败", "failed");
  }
}

function setManagementEfficiencyStatus(text, tone = "idle") {
  elements.managementEfficiencyStatus.textContent = text;
  elements.managementEfficiencyStatus.className =
    `status-pill ${tone}`;
}

function managementFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatManagementMetric(value, digits = 2) {
  const numeric = managementFiniteNumber(value);
  if (numeric === null) {
    return "--";
  }
  return numeric.toFixed(digits);
}

function formatManagementPercent(value, digits = 2) {
  const numeric = managementFiniteNumber(value);
  if (numeric === null) {
    return "--";
  }
  return `${numeric > 0 ? "+" : ""}${numeric.toFixed(digits)}%`;
}

function renderManagementKpis(container, result) {
  container.replaceChildren();
  const multipleDatasets = Number(result.dataset_count || 0) > 1;
  const averagePrefix = multipleDatasets ? "平均" : "";
  const items = [
    ["初始调度方法", result.initial_scheduling_method || "--"],
    ...(
      Object.keys(result.initial_merged_objectives || {}).length > 0
        ? [[
            "联合方案目标",
            [
              result.initial_merged_objectives.makespan != null
                ? `M=${formatManagementMetric(
                    result.initial_merged_objectives.makespan,
                    1
                  )}`
                : null,
              result.initial_merged_objectives.energy != null
                ? `E=${formatManagementMetric(
                    result.initial_merged_objectives.energy,
                    1
                  )}`
                : null,
              result.initial_merged_objectives.penalty != null
                ? `P=${formatManagementMetric(
                    result.initial_merged_objectives.penalty,
                    1
                  )}`
                : null,
            ].filter(Boolean).join(" / ") || "--",
          ]]
        : []
    ),
    [
      `${averagePrefix}最大完工时间 Cmax`,
      formatManagementMetric(result.makespan, 1),
    ],
    [
      `${averagePrefix}总能耗`,
      formatManagementMetric(result.energy, 1),
    ],
    [
      `${averagePrefix}交付成本`,
      formatManagementMetric(result.penalty, 1),
    ],
    ["完成作业", `${formatManagementMetric(result.finished_jobs, 0)} / ${formatManagementMetric(result.total_jobs, 0)}`],
    ["取消作业", formatManagementMetric(result.canceled_jobs, 0)],
    ["重调度次数", formatManagementMetric(result.reoptimization_count, 0)],
    [
      "初始调度耗时",
      `${formatManagementMetric(result.initial_scheduling_runtime_seconds, 2)} s`,
    ],
    [
      "场景运行耗时",
      `${formatManagementMetric(result.runtime_seconds, 2)} s`,
    ],
    ...(
      result.manual_workflow
        ? [
            [
              "人工事件单 / 作废",
              `${formatManagementMetric(result.manual_workflow.episode_count, 0)} / ${formatManagementMetric(result.manual_workflow.obsolete_count, 0)}`,
            ],
            [
              "平均决策时延",
              `${formatManagementMetric(result.manual_workflow.avg_decision_delay, 1)} min`,
            ],
            [
              "人工排队等待",
              `${formatManagementMetric(result.manual_workflow.avg_queue_wait, 1)} min`,
            ],
          ]
        : []
    ),
  ];
  for (const [label, value] of items) {
    const card = document.createElement("div");
    card.className = "management-kpi";
    const title = document.createElement("span");
    title.textContent = label;
    const strong = document.createElement("strong");
    strong.textContent = value;
    card.append(title, strong);
    container.append(card);
  }
}

function managementInstanceOptimizationRate(item, objectiveKey) {
  const manualValue = managementFiniteNumber(item?.manual?.[objectiveKey]);
  const closedValue = managementFiniteNumber(item?.closed_loop?.[objectiveKey]);
  if (
    !item?.success
    || manualValue === null
    || closedValue === null
    || manualValue === 0
  ) {
    return null;
  }
  return managementFiniteNumber(
    (manualValue - closedValue) / Math.abs(manualValue) * 100,
  );
}

function renderManagementComparison(result) {
  elements.managementComparisonDeltas.replaceChildren();
  const comparison = { ...(result.comparison || {}) };
  const averagePrefix = Number(result.dataset_count || 0) > 1
    ? "平均"
    : "";
  const items = [
    [
      `${averagePrefix}能耗优化率`,
      comparison.energy_optimization_rate,
      false,
      true,
    ],
    [
      `${averagePrefix}交付成本优化率`,
      comparison.penalty_optimization_rate,
      false,
      true,
    ],
    ["完成作业差", comparison.finished_jobs_delta, false, false],
    [
      "重调度次数差",
      comparison.reoptimization_count_delta,
      true,
      false,
    ],
    [
      "运行耗时差",
      comparison.runtime_delta_seconds,
      true,
      false,
      "s",
    ],
  ];
  for (const [label, value, lowerIsBetter, percent, suffix = ""] of items) {
    const card = document.createElement("div");
    card.className = "management-delta-card";
    const numeric = managementFiniteNumber(value);
    if (result.status === "pending_review" || numeric === null) {
      card.classList.add("pending");
    } else if (numeric < 0) {
      card.classList.add(lowerIsBetter ? "good" : "bad");
    } else if (numeric > 0) {
      card.classList.add(lowerIsBetter ? "bad" : "good");
    }
    const title = document.createElement("span");
    title.textContent = label;
    const strong = document.createElement("strong");
    strong.textContent = numeric !== null
      ? `${numeric > 0 ? "+" : ""}${formatManagementMetric(numeric)}${percent ? "%" : suffix}`
      : "--";
    card.append(title, strong);
    elements.managementComparisonDeltas.append(card);
  }
  renderManagementDualMetricCards(result);
}

function renderManagementDualMetricCards(result) {
  const container = elements.managementDualMetricCards;
  if (!container) {
    return;
  }
  container.replaceChildren();
  const dual = result?.dual_metrics || {};
  const formatPct = (val) => (
    typeof val === "number" && Number.isFinite(val)
      ? `${val > 0 ? "+" : ""}${val.toFixed(2)}%`
      : "--"
  );
  const effMacro = dual.efficiency_improvement_macro || {};
  const r1Macro = dual.response_metric_1_makespan_macro || {};
  const targets = { ...(result.config_snapshot || {}), ...(dual.targets || {}) };
  const cards = [
    [
      "异常响应时间降低",
      r1Macro,
      targets.response_time_reduction_target,
      dual.response_metric_1_target_met,
    ],
    [
      "异常管控效率提升",
      effMacro,
      targets.efficiency_improvement_target,
      dual.efficiency_target_met,
    ],
  ];
  for (const [label, metric, configuredTarget, targetMet] of cards) {
    const target = managementFiniteNumber(configuredTarget);
    const value = managementFiniteNumber(metric.value);
    const pending = dual.status !== "ok" || metric.status !== "ok"
      || target === null || value === null;
    const card = document.createElement("div");
    card.className = "management-delta-card";
    card.classList.add("management-core-metric-card");
    if (pending) {
      card.classList.add("pending");
    } else if (targetMet === true && value > target) {
      card.classList.add("good");
    } else {
      card.classList.add("bad");
    }
    const title = document.createElement("span");
    title.className = "management-core-metric-title";
    title.textContent = `${label}（${target === null ? "阈值待复核" : `> ${target}%`}）`;
    const strong = document.createElement("strong");
    strong.className = "management-core-metric-value";
    strong.textContent = formatPct(value);
    const status = document.createElement("span");
    status.className = "management-core-metric-status";
    status.textContent = pending ? "待复核" : (
      targetMet === true && value > target ? "达标" : "未达标"
    );
    card.append(title, strong, status);
    container.append(card);
  }
}

function managementDerivedL2Counts(result, modeKey) {
  const results = Array.isArray(result?.results) ? result.results : [];
  const topPairs = new Map(
    (result?.dual_metrics?.per_dataset || []).map(
      (pair) => [pair?.dataset_id, pair]
    )
  );
  let checkCount = 0;
  let alarmCount = 0;
  let anomalyCount = 0;
  let hasL2Data = false;
  for (const item of results) {
    const trackSummary = item?.eval_track_summary || {};
    if (trackSummary.l2_mode_active !== true) {
      continue;
    }
    hasL2Data = true;
    const processCount = (
      item?.manual?.process_definitions
      || item?.closed_loop?.process_definitions
      || []
    ).length || 4;
    const pollsPerMachine = managementFiniteNumber(
      trackSummary.poll_count_per_machine
    );
    if (pollsPerMachine !== null) {
      checkCount += Math.max(0, Math.trunc(pollsPerMachine)) * processCount;
    }
    const pair = item?.dual_metrics || topPairs.get(item?.dataset_id) || {};
    const anomalies = managementFiniteNumber(pair.truth_count);
    if (anomalies !== null) {
      anomalyCount += Math.max(0, Math.trunc(anomalies));
    } else {
      const summaryTruth = managementFiniteNumber(trackSummary.truth_count);
      if (summaryTruth !== null) {
        anomalyCount += Math.max(0, Math.trunc(summaryTruth));
      }
    }
    const modeTrack = pair?.[modeKey] || {};
    const tp = managementFiniteNumber(modeTrack.tp_count);
    const fp = managementFiniteNumber(modeTrack.fp_count);
    if (tp !== null || fp !== null) {
      alarmCount += Math.max(0, Math.trunc(tp || 0))
        + Math.max(0, Math.trunc(fp || 0));
    }
  }
  return hasL2Data ? {
    equipment_model_check_count: checkCount,
    equipment_model_alarm_count: alarmCount,
    machine_anomaly_count: anomalyCount,
  } : null;
}

function renderManagementEventCounts(result) {
  elements.managementEventCounts.replaceChildren();
  const keys = [
    ["订单插单", "order_insert_count"],
    ["检测批次", "equipment_model_check_count"],
    ["模型告警", "equipment_model_alarm_count"],
    ["真实设备异常", "machine_anomaly_count"],
    ["设备恢复事件", "machine_recovery_count"],
  ];
  for (const modeKey of ["manual", "closed_loop"]) {
    const wrapper = document.createElement("div");
    wrapper.className = "management-event-mode-group";
    const heading = document.createElement("h4");
    heading.textContent = modeKey === "manual" ? "人工管控" : "闭环管控";
    wrapper.append(heading);
    const data = result[modeKey] || {};
    const derived = managementDerivedL2Counts(result, modeKey);
    const resolvedData = { ...data };
    if (derived) {
      for (const key of [
        "equipment_model_check_count",
        "equipment_model_alarm_count",
        "machine_anomaly_count",
      ]) {
        const reported = managementFiniteNumber(data[key]);
        if ((reported === null || reported <= 0) && derived[key] > 0) {
          resolvedData[key] = derived[key];
        }
      }
    }
    for (const [label, key] of keys) {
      const row = document.createElement("div");
      row.className = "management-event-row";
      const name = document.createElement("span");
      name.textContent = label;
      const value = document.createElement("strong");
      value.textContent = formatManagementMetric(resolvedData[key], 0);
      row.append(name, value);
      wrapper.append(row);
    }
    elements.managementEventCounts.append(wrapper);
  }
}

function renderClosedLoopMethodSummary(config) {
  elements.closedLoopMethodSummary.replaceChildren();
  const labels = {
    initial_scheduling_method: "初始调度",
    order_anomaly_method: "订单异常",
    equipment_anomaly_method: "设备异常",
  };
  for (const [key, label] of Object.entries(labels)) {
    const badge = document.createElement("span");
    badge.className = "management-method-badge";
    badge.textContent = `${label} · ${config[key] || "Greedy"}`;
    elements.closedLoopMethodSummary.append(badge);
  }
}

function renderManagementDatasetResults(result) {
  elements.managementDatasetResults.replaceChildren();
  const results = result.results || [];
  if (results.length === 0) {
    elements.managementDatasetResults.textContent = "暂无数据集结果";
    return;
  }
  const table = document.createElement("table");
  table.className = "management-dataset-table";
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  const titles = [
    "数据集",
    "L2 状态",
    "真值异常",
    "人工检出（TP/真值）",
    "闭环检出（TP/真值）",
    "人工 Cmax",
    "闭环 Cmax",
    "Cmax 缩短率",
    "效率提升率",
    "能耗优化率",
    "交付成本优化率",
    "状态",
  ];
  for (const title of titles) {
    const cell = document.createElement("th");
    cell.textContent = title;
    headRow.append(cell);
  }
  head.append(headRow);
  const body = document.createElement("tbody");
  for (const [resultIndex, item] of results.entries()) {
    const row = document.createElement("tr");
    row.classList.add("management-dataset-result-row");
    row.addEventListener("click", () => {
      app.managementSelectedResult = item;
      renderManagementGanttComparison(item);
      for (const candidate of table.querySelectorAll("tr.selected")) {
        candidate.classList.remove("selected");
      }
      row.classList.add("selected");
    });
    if (!item.success) {
      const datasetCell = document.createElement("td");
      datasetCell.textContent = item.dataset_id
        ? datasetDisplayLabel({ id: item.dataset_id })
        : "--";
      const errorCell = document.createElement("td");
      errorCell.colSpan = titles.length - 1;
      errorCell.className = "management-dataset-error";
      errorCell.textContent = item.error || "运行失败";
      row.append(datasetCell, errorCell);
      body.append(row);
      continue;
    }
    const comparison = item.comparison || {};
    const pair = item.dual_metrics || {};
    const truthCount = managementFiniteNumber(pair.truth_count);
    const l2Active = pair.l2_mode_active
      ?? item.eval_track_summary?.l2_mode_active;
    const detectionSummary = (track) => {
      const tp = managementFiniteNumber(track?.tp_count);
      const rate = managementFiniteNumber(track?.efficiency_rate);
      if (tp === null || truthCount === null || rate === null) {
        return "--";
      }
      return `${tp}/${truthCount}（${(rate * 100).toFixed(1)}%）`;
    };
    let statusLabel = "--";
    if (l2Active === false || pair.l2_mode_active === false) {
      statusLabel = "L2 降级";
    } else if (pair.status === "ok") {
      statusLabel = "指标完整";
    } else if (pair.status === "pending_review") {
      statusLabel = "待复核";
    }
    const values = [
      datasetDisplayLabel({ id: item.dataset_id }),
      l2Active === true ? "启用" : (l2Active === false ? "降级" : "--"),
      truthCount === null ? "--" : formatManagementMetric(truthCount, 0),
      detectionSummary(pair.manual),
      detectionSummary(pair.closed_loop),
      formatManagementMetric(item.manual?.makespan, 1),
      formatManagementMetric(item.closed_loop?.makespan, 1),
      formatManagementPercent(pair.r1_k),
      formatManagementPercent(pair.g_k),
      formatManagementPercent(comparison.energy_optimization_rate),
      formatManagementPercent(comparison.penalty_optimization_rate),
      statusLabel,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    body.append(row);
  }
  table.append(head, body);
  elements.managementDatasetResults.append(table);
}

function managementGanttRows(schedule) {
  return (schedule || []).filter((row) => (
    Number.isFinite(Number(row.machine_id))
    && Number.isFinite(Number(row.start_time))
    && Number.isFinite(Number(row.end_time))
  )).map((row) => ({
    ...row,
    machine_id: Number(row.machine_id),
    start_time: Number(row.start_time),
    end_time: Number(row.end_time),
    job_id: Number(row.job_id),
    operation_id: Number(row.operation_id),
  }));
}

function managementGanttMaxTime(manualRows, closedRows) {
  return Math.max(
    0,
    ...[...manualRows, ...closedRows].map((row) => row.end_time),
  );
}

function managementGanttProcessLayout(rows, processDefinitions) {
  const globalMachineIds = new Set(
    rows.map((row) => row.machine_id)
  );
  const definitions = (
    Array.isArray(processDefinitions) && processDefinitions.length > 0
      ? processDefinitions
      : [{
          id: 1,
          name: "工艺 1",
          machine_offset: 0,
          machine_count: Math.max(-1, ...globalMachineIds) + 1,
        }]
  );
  const categories = [];
  const categoryIndexByGlobalMachine = new Map();
  const machineMetaByGlobalMachine = new Map();
  for (const process of definitions) {
    const offset = Number(process.machine_offset || 0);
    const count = Number(process.machine_count || 0);
    for (let localMachineId = 0; localMachineId < count; localMachineId += 1) {
      const globalMachineId = offset + localMachineId;
      if (!globalMachineIds.has(globalMachineId)) {
        continue;
      }
      const categoryIndex = categories.length;
      const localLabel = `${process.name || `工艺${process.id}`}M${String(
        localMachineId + 1
      ).padStart(2, "0")}`;
      categories.push(localLabel);
      categoryIndexByGlobalMachine.set(
        globalMachineId,
        categoryIndex,
      );
      machineMetaByGlobalMachine.set(
        globalMachineId,
        {
          processName: process.name || `工艺 ${process.id}`,
          localLabel,
        },
      );
    }
  }
  return {
    categories,
    categoryIndexByGlobalMachine,
    machineMetaByGlobalMachine,
  };
}

function renderManagementGanttChart(
  element,
  rows,
  maxTime,
  label,
  processDefinitions,
) {
  if (typeof window.echarts === "undefined" || !element) {
    element?.replaceChildren();
    return null;
  }
  const layout = managementGanttProcessLayout(
    rows,
    processDefinitions,
  );
  const data = rows.map((row) => ({
    meta: layout.machineMetaByGlobalMachine.get(row.machine_id),
    name: label,
    value: [
      row.start_time,
      row.end_time,
      layout.categoryIndexByGlobalMachine.get(row.machine_id),
      row.job_id,
      row.operation_id,
      row.stage_id ?? 1,
      (
        layout.machineMetaByGlobalMachine.get(row.machine_id)
        || {}
      ).processName || `工艺 ${row.stage_id ?? 1}`,
      (
        layout.machineMetaByGlobalMachine.get(row.machine_id)
        || {}
      ).localLabel || `M${row.machine_id}`,
    ],
    itemStyle: {
      color: `hsl(${jobHue(row.job_id)} 70% 46%)`,
    },
  }));
  element.style.height = `${Math.max(
    420,
    layout.categories.length * 22 + 100,
  )}px`;
  const chart = window.echarts.init(element);
  chart.setOption({
    animation: false,
    grid: {
      left: 70,
      right: 18,
      top: 18,
      bottom: 42,
    },
    tooltip: {
      trigger: "item",
      formatter(params) {
        const value = params.value || [];
        return [
          `${label}`,
          `机器 ${value[7]}`,
          `作业 J${value[3]} · 工序 O${value[4]}`,
          `开始：${formatTime(value[0])}`,
          `结束：${formatTime(value[1])}`,
        ].join("<br>");
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: maxTime,
      axisLabel: { color: "#607985" },
      splitLine: { lineStyle: { color: "rgba(32,72,92,0.1)" } },
    },
    yAxis: {
      type: "category",
      data: layout.categories,
      axisLabel: { color: "#607985" },
      splitLine: { lineStyle: { color: "rgba(32,72,92,0.1)" } },
    },
    series: [{
      type: "custom",
      renderItem(params, api) {
        const categoryIndex = api.value(2);
        const start = api.coord([api.value(0), categoryIndex]);
        const end = api.coord([api.value(1), categoryIndex]);
        const height = api.size([0, 1])[1] * 0.62;
        const rect = {
          type: "rect",
          shape: {
            x: start[0],
            y: end[1] - height / 2,
            width: Math.max(1, end[0] - start[0]),
            height,
          },
          style: api.style(),
        };
        return rect;
      },
      encode: {
        x: [0, 1],
        y: 2,
      },
      data,
    }],
    dataZoom: [{
      type: "inside",
      id: "management-gantt-x",
      xAxisIndex: 0,
      start: 0,
      end: 100,
    }],
  });
  return chart;
}

function disposeManagementGanttCharts() {
  for (const chart of app.managementGanttCharts) {
    chart?.dispose();
  }
  app.managementGanttCharts = [];
}

function renderManagementGanttComparison(item) {
  disposeManagementGanttCharts();
  if (!item?.success) {
    elements.managementGanttComparisonSection.classList.add("hidden");
    elements.managementGanttManual.replaceChildren();
    elements.managementGanttClosed.replaceChildren();
    elements.managementGanttManualMakespan.textContent = "--";
    elements.managementGanttClosedMakespan.textContent = "--";
    return;
  }
  elements.managementGanttComparisonSection.classList.remove("hidden");
  elements.managementGanttDatasetTitle.textContent =
    item.dataset_id
      ? datasetDisplayLabel({ id: item.dataset_id })
      : "所选数据集";
  const manualRows = managementGanttRows(item.manual?.schedule);
  const closedRows = managementGanttRows(item.closed_loop?.schedule);
  const processDefinitions =
    item.manual?.process_definitions
    || item.closed_loop?.process_definitions
    || [];
  const maxTime = managementGanttMaxTime(manualRows, closedRows);
  elements.managementGanttManualMakespan.textContent =
    `Makespan ${formatManagementMetric(item.manual?.makespan, 1)}`;
  elements.managementGanttClosedMakespan.textContent =
    `Makespan ${formatManagementMetric(item.closed_loop?.makespan, 1)}`;
  const manualChart = renderManagementGanttChart(
    elements.managementGanttManual,
    manualRows,
    maxTime,
    "人工管控",
    processDefinitions,
  );
  const closedChart = renderManagementGanttChart(
    elements.managementGanttClosed,
    closedRows,
    maxTime,
    "闭环管控",
    processDefinitions,
  );
  if (manualChart && closedChart) {
    app.managementGanttCharts = [manualChart, closedChart];
    window.echarts.connect("management-gantt-compare");
    syncManagementGanttZoom(manualChart, closedChart);
  }
}

function syncManagementGanttZoom(leftChart, rightChart) {
  let syncing = false;
  const applyZoom = (source, target) => {
    source.on("datazoom", () => {
      if (syncing) {
        return;
      }
      syncing = true;
      const zoom = source.getOption()?.dataZoom?.[0] || {};
      target.dispatchAction({
        type: "dataZoom",
        dataZoomIndex: 0,
        start: zoom.start,
        end: zoom.end,
      });
      syncing = false;
    });
  };
  applyZoom(leftChart, rightChart);
  applyZoom(rightChart, leftChart);
}

function resizeManagementGanttCharts() {
  for (const chart of app.managementGanttCharts) {
    chart?.resize();
  }
}

function managementTimelineEventLabel(item, event) {
  const details = event.details || {};
  if (event.trigger === "order_insert") {
    return `订单插入 · 新增 ${details.job_count ?? "--"} 个作业`;
  }
  if (
    event.trigger === "equipment_anomaly"
    || event.trigger === "equipment_recovery"
  ) {
    const processId = Number(details.process_id || 1);
    const process = (item.manual?.process_definitions || [])
      .find((definition) => Number(definition.id) === processId);
    const processName = process?.name || `工艺 ${processId}`;
    const localMachine = Math.max(
      1,
      Number(details.machine_id || 0)
        - Number(process?.machine_offset || 0)
        + 1,
    );
    if (event.trigger === "equipment_recovery") {
      return `设备恢复 · ${processName}M${String(localMachine).padStart(2, "0")}`;
    }
    return `设备异常 · ${processName}M${String(localMachine).padStart(2, "0")}`
      + ` · ${machineAnomalyDisplayName(details.anomaly_type)}`;
  }
  return event.trigger || "异常事件";
}

function renderManagementCallDetails(result) {
  const lines = [];
  for (const item of result.results || []) {
    const datasetLabel = item.dataset_id
      ? datasetDisplayLabel({ id: item.dataset_id })
      : "未知数据集";
    lines.push(`【${datasetLabel}】`);
    if (!item.success) {
      lines.push(`运行失败：${item.error || "未知错误"}`, "");
      continue;
    }
    const pair = item.dual_metrics || {};
    const trackSummary = item.eval_track_summary || {};
    const l2Active = pair.l2_mode_active ?? trackSummary.l2_mode_active;
    const trackCounts = (track) => (
      `TP/FN/FP ${formatManagementMetric(track?.tp_count, 0)}/`
      + `${formatManagementMetric(track?.fn_count, 0)}/`
      + `${formatManagementMetric(track?.fp_count, 0)}`
    );
    lines.push(
      `  双轨评测：${l2Active === true ? "L2 启用" : (l2Active === false ? "L2 降级" : "--")}`
      + ` · 真值 ${formatManagementMetric(pair.truth_count, 0)}`
      + ` · 人工 ${trackCounts(pair.manual)}`
      + ` · 闭环 ${trackCounts(pair.closed_loop)}`,
    );
    if (trackSummary.fallback_reason) {
      lines.push(`  L2 降级原因：${trackSummary.fallback_reason}`);
    }
    for (const [modeKey, modeLabel] of [
      ["manual", "人工管控"],
      ["closed_loop", "闭环管控"],
    ]) {
      const mode = item[modeKey] || {};
      lines.push(`${modeLabel}`);
      lines.push(
        `  初始调度：${mode.initial_scheduling_method || "--"}`,
      );
      const timeline = mode.event_timeline || [];
      const triggered = timeline.filter(
        (event) => event.triggered_reoptimization,
      );
      if (triggered.length === 0) {
        lines.push("  没有异常事件触发重调度。");
      } else {
        for (const event of triggered) {
          const methods = [
            ...new Set(
              (event.reoptimization_calls || [])
                .map((call) => {
                  if (!call?.method) {
                    return null;
                  }
                  if (String(call.method).toUpperCase() === "HLS") {
                    const seed = managementFiniteNumber(call?.config?.seed);
                    const iterations = managementFiniteNumber(
                      call?.config?.max_iter_count
                    );
                    if (seed !== null && iterations !== null) {
                      return `HLS（seed ${seed} · ${iterations} 次迭代）`;
                    }
                  }
                  const budget = managementFiniteNumber(
                    call?.config?.total_time_seconds
                    ?? call?.config?.timeout
                  );
                  return budget === null
                    ? call.method
                    : `${call.method}（${formatManagementMetric(budget, 0)} s）`;
                })
                .filter(Boolean),
            ),
          ];
          lines.push(
            `  T+${Number(event.timestamp).toFixed(3)} `
            + `${managementTimelineEventLabel(item, event)} `
            + `→ 重调度 ${methods.join(" / ") || "--"}`,
          );
        }
      }
      const notTriggered = timeline.filter(
        (event) => !event.triggered_reoptimization,
      );
      if (notTriggered.length > 0) {
        lines.push("  未触发重调度的异常：");
        for (const event of notTriggered) {
          lines.push(
            `  T+${Number(event.timestamp).toFixed(3)} `
            + managementTimelineEventLabel(item, event),
          );
        }
      }
      lines.push("");
    }
  }
  elements.managementCallOutput.textContent = lines.length > 0
    ? lines.join("\n").trim()
    : "没有可显示的调度方法调用明细。";
}

function managementProgressStatusLabel(status) {
  return {
    queued: "等待中",
    running: "运行中",
    completed: "已完成",
    failed: "失败",
  }[status] || status || "未知";
}

function renderManagementProgress(progress) {
  const datasets = progress.datasets || [];
  const requested = Number(progress.requested || datasets.length);
  const finished = Number(progress.finished || 0);
  const overall = Number(progress.overall_progress || 0);
  elements.managementProgressSummary.textContent = requested
    ? `完成 ${finished} / ${requested} · 总进度 ${overall.toFixed(1)}%`
    : "尚未运行";
  elements.managementInstanceProgressList.replaceChildren();
  if (datasets.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "运行对比后可查看每个数据集的进度。";
    elements.managementInstanceProgressList.append(empty);
    return;
  }
  for (const instance of datasets) {
    const row = document.createElement("article");
    row.className =
      `management-instance-progress ${instance.status || "queued"}`;
    const heading = document.createElement("div");
    heading.className = "management-instance-progress-heading";
    const name = document.createElement("strong");
    name.textContent = datasetDisplayLabel({
      id: instance.dataset_id,
    });
    const status = document.createElement("span");
    status.textContent = managementProgressStatusLabel(
      instance.status,
    );
    heading.append(name, status);
    row.append(heading);
    for (const [modeKey, modeLabel] of [
      ["manual", "异常人工管控"],
      ["closed_loop", "异常闭环管控"],
    ]) {
      const mode = instance.mode_progress?.[modeKey] || {};
      const counts = mode.job_state_counts;
      const section = document.createElement("section");
      section.className = "management-progress-mode";
      const title = document.createElement("h4");
      title.textContent = modeLabel;
      section.append(title);
      if (!counts) {
        const empty = document.createElement("p");
        empty.textContent = instance.error
          || "等待进入异常场景";
        section.append(empty);
      } else {
        const processCounts = new Map(
          (counts.process_jobs || []).map((process) => [
            Number(process.process_id),
            Number(process.job_count || 0),
          ]),
        );
        const table = document.createElement("table");
        const head = document.createElement("thead");
        const headRow = document.createElement("tr");
        for (const label of [
          "等待",
          "冲压",
          "焊装",
          "涂装",
          "总装",
          "已完成",
        ]) {
          const cell = document.createElement("th");
          cell.textContent = label;
          headRow.append(cell);
        }
        head.append(headRow);
        const body = document.createElement("tbody");
        const countRow = document.createElement("tr");
        for (const value of [
          counts.waiting_jobs ?? 0,
          processCounts.get(1) ?? 0,
          processCounts.get(2) ?? 0,
          processCounts.get(3) ?? 0,
          processCounts.get(4) ?? 0,
          counts.completed_jobs ?? 0,
        ]) {
          const cell = document.createElement("td");
          cell.textContent = String(value);
          countRow.append(cell);
        }
        body.append(countRow);
        table.append(head, body);
        section.append(table);
        const time = document.createElement("small");
        time.textContent = `当前运行时刻 T+${
          Number(mode.current_time || 0).toFixed(2)
        }`;
        section.append(time);
      }
      row.append(section);
    }
    elements.managementInstanceProgressList.append(row);
  }
}

async function pollManagementEfficiencyProgress() {
  if (app.managementProgressTimer !== null) {
    window.clearTimeout(app.managementProgressTimer);
    app.managementProgressTimer = null;
  }
  try {
    const response = await fetch("/api/management-efficiency/progress", {
      cache: "no-store",
    });
    const progress = await response.json();
    if (!response.ok) {
      throw new Error(progress.error || `HTTP ${response.status}`);
    }
    renderManagementProgress(progress);
    if (progress.active || app.managementRunning) {
      app.managementProgressTimer = window.setTimeout(
        pollManagementEfficiencyProgress,
        1000,
      );
    }
  } catch (error) {
    elements.managementProgressSummary.textContent =
      `进度读取失败：${error.message}`;
    if (app.managementRunning) {
      app.managementProgressTimer = window.setTimeout(
        pollManagementEfficiencyProgress,
        2000,
      );
    }
  }
}

async function runManagementEfficiencyComparison() {
  if (app.managementRunning) {
    return;
  }
  app.managementRunning = true;
  elements.runManagementEfficiencyButton.disabled = true;
  setManagementEfficiencyStatus("对比运行中", "running");
  elements.managementCallOutput.textContent = "正在运行人工管控和闭环管控场景...";
  elements.managementProgressSummary.textContent = "正在初始化各实例...";
  elements.managementInstanceProgressList.replaceChildren();
  void pollManagementEfficiencyProgress();
  try {
    const config = readManagementComparisonConfig();
    if (config.dataset_ids.length === 0) {
      throw new Error("请至少选择一个测试数据集。");
    }
    const response = await fetch("/api/management-efficiency/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      if (result.dual_metrics) {
        renderManagementComparison(result);
      }
      const failedResults = (result.results || []).filter(
        (item) => !item.success,
      );
      const failureDetail = failedResults
        .slice(0, 3)
        .map((item) => {
          const label = item.dataset_id
            ? datasetDisplayLabel({ id: item.dataset_id })
            : "未知数据集";
          return `${label}：${item.error || "运行失败"}`;
        })
        .join("；");
      throw new Error(
        result.error
        || failureDetail
        || `对比请求失败（HTTP ${response.status}）`
      );
    }
    renderManagementKpis(elements.manualManagementKpis, result.manual);
    renderManagementKpis(elements.closedManagementKpis, result.closed_loop);
    renderManagementComparison(result);
    renderManagementEventCounts(result);
    renderManagementDatasetResults(result);
    const firstSuccessfulResult = (result.results || []).find(
      (item) => item.success
    );
    app.managementSelectedResult = firstSuccessfulResult || null;
    renderManagementGanttComparison(firstSuccessfulResult);
    renderClosedLoopMethodSummary(result.closed_loop_config || {});
    renderManagementCallDetails(result);
    const dualStatus = result.dual_metrics?.status;
    const dualSummary = dualStatus === "pending_review"
      ? " · 指标待复核"
      : (
          result.dual_metrics?.overall_target_met
            ? " · 双指标达标"
            : " · 双指标未达"
        );
    setManagementEfficiencyStatus(
      `对比完成 · ${result.completed_datasets}/${result.requested_datasets}`
        + ` · 并行 ${result.parallel_workers}`
        + dualSummary,
      dualStatus === "pending_review" ? "idle" : "finished",
    );
  } catch (error) {
    setManagementEfficiencyStatus("对比失败", "failed");
    elements.managementCallOutput.textContent = error.message;
  } finally {
    app.managementRunning = false;
    elements.runManagementEfficiencyButton.disabled = false;
    window.setTimeout(pollManagementEfficiencyProgress, 250);
  }
}

function setModelTestTab(tab) {
  const localInferenceKinds = LOCAL_INFERENCE_UI_SPECS.map(
    (spec) => spec.kind,
  );
  const normalized = [
    "hls",
    "lns",
    "construction",
    "kg",
    "motor",
    "screw",
    ...localInferenceKinds,
  ].includes(tab)
    ? tab
    : "stamping";
  app.activeModelTestTab = normalized;
  const showingHls = normalized === "hls";
  const showingLns = normalized === "lns";
  const showingConstruction = normalized === "construction";
  const showingKg = normalized === "kg";
  const showingMotor = normalized === "motor";
  const showingScrew = normalized === "screw";
  const showingAnomaly = normalized === "anomaly";
  elements.anomalyModelPanel?.classList.toggle(
    "hidden",
    !showingAnomaly,
  );
  elements.hlsModelPanel.classList.toggle("hidden", !showingHls);
  elements.lnsModelPanel.classList.toggle("hidden", !showingLns);
  elements.constructionModelPanel.classList.toggle(
    "hidden",
    !showingConstruction,
  );
  elements.kgModelPanel?.classList.toggle("hidden", !showingKg);
  elements.motorModelPanel?.classList.toggle("hidden", !showingMotor);
  elements.screwModelPanel?.classList.toggle("hidden", !showingScrew);
  elements.anomalyModelTab?.classList.toggle("active", showingAnomaly);
  elements.hlsModelTab.classList.toggle("active", showingHls);
  elements.lnsModelTab.classList.toggle("active", showingLns);
  elements.constructionModelTab.classList.toggle(
    "active",
    showingConstruction,
  );
  elements.kgModelTab?.classList.toggle("active", showingKg);
  elements.motorModelTab?.classList.toggle("active", showingMotor);
  elements.screwModelTab?.classList.toggle("active", showingScrew);
  elements.anomalyModelTab?.setAttribute(
    "aria-selected",
    String(showingAnomaly),
  );
  elements.hlsModelTab.setAttribute(
    "aria-selected",
    String(showingHls),
  );
  elements.lnsModelTab.setAttribute(
    "aria-selected",
    String(showingLns),
  );
  elements.constructionModelTab.setAttribute(
    "aria-selected",
    String(showingConstruction),
  );
  elements.kgModelTab?.setAttribute("aria-selected", String(showingKg));
  elements.motorModelTab?.setAttribute(
    "aria-selected",
    String(showingMotor),
  );
  elements.screwModelTab?.setAttribute(
    "aria-selected",
    String(showingScrew),
  );
  for (const spec of LOCAL_INFERENCE_UI_SPECS) {
    const showing = normalized === spec.kind;
    spec.panel?.classList.toggle("hidden", !showing);
    spec.tab?.classList.toggle("active", showing);
    spec.tab?.setAttribute("aria-selected", String(showing));
  }
  syncModelTestDatasets();
  setModelTestStatus("等待测试", "idle");
  resetModelTestResult();
  window.KGPanel?.onModelTestTabChanged?.(normalized);
}

function fillSelectOptions(select, options, selectedValue) {
  select.replaceChildren();
  for (const optionData of options) {
    const option = document.createElement("option");
    option.value = String(optionData.value);
    option.textContent = optionData.label;
    select.append(option);
  }
  if (
    selectedValue !== undefined
    && [...select.options].some(
      (option) => option.value === String(selectedValue),
    )
  ) {
    select.value = String(selectedValue);
  }
}

function datasetDisplayLabel(dataset) {
  const source = String(dataset.id || dataset.name || "");
  return source;
}

function datasetFamily(dataset) {
  if (dataset.family) {
    return String(dataset.family);
  }
  const source = String(dataset.id || dataset.name || "");
  const amjsMatch = source.match(/^AMJS\.(T[1-4])\.\d{3}$/);
  if (amjsMatch) {
    return {
      T1: "barnes",
      T2: "brandimarte",
      T3: "dauzere",
      T4: "hurink",
    }[amjsMatch[1]];
  }
  return source.split(".").find(Boolean) || "";
}

function constructionMethodDisplayName(method) {
  return modelTestMethodDisplayName(method);
}

function modelTestMethodKey(method) {
  return String(method ?? "")
    .trim()
    .toLowerCase()
    .replace(/\s*[（(]\s*(?:19|20)\d{2}\s*[）)]\s*$/, "");
}

function modelTestMethodBaseDisplayName(method) {
  const key = modelTestMethodKey(method);
  if (key === "influenceawareconstruct" || key === "iac") {
    return "IAC";
  }
  if (key === "drl-lns" || key === "drl_lns") {
    return "LNS";
  }
  if (key === "drl") {
    return "DRL";
  }
  if (key === "hcpga") {
    return "HCPGA";
  }
  if (key === "nco") {
    return "NCO";
  }
  return method;
}

function modelTestMethodYear(method) {
  return MODEL_TEST_METHOD_YEARS[modelTestMethodKey(method)] || null;
}

function modelTestMethodDisplayName(method) {
  const baseName = modelTestMethodBaseDisplayName(method);
  const year = modelTestMethodYear(method);
  return year ? `${baseName}（${year}）` : baseName;
}

function isOurModelTestMethod(method) {
  return OUR_MODEL_TEST_METHOD_KEYS.has(modelTestMethodKey(method));
}

function createOurMethodBadge(text = OUR_MODEL_TEST_METHOD_BADGE) {
  const badge = document.createElement("span");
  badge.className = "our-method-badge";
  badge.textContent = text;
  return badge;
}

function markOurMethodElement(element, method) {
  const isOurMethod = isOurModelTestMethod(method);
  element.classList.toggle("our-method-highlight", isOurMethod);
  return isOurMethod;
}

function appendModelTestMethodLabel(container, method) {
  const methodLabel = document.createElement("span");
  methodLabel.className = "model-method-label";
  methodLabel.textContent = modelTestMethodDisplayName(method);
  container.append(methodLabel);
  markOurMethodElement(container, method);
  if (isOurModelTestMethod(method)) {
    container.append(createOurMethodBadge());
  }
}

function modelTestMethodSummaryItem(label, method) {
  const item = {
    label,
    value: modelTestMethodDisplayName(method) || "--",
  };
  if (isOurModelTestMethod(method)) {
    item.badge = OUR_MODEL_TEST_METHOD_BADGE;
    item.highlight = true;
  }
  return item;
}

function localInferenceTestKind(payload) {
  const testType = String(payload?.test_type || "").trim().toLowerCase();
  const kind = testType.replace(/_suite$/, "");
  return kind === "final-assembly" ? "final_assembly" : kind;
}

function isOurLocalInferenceMethod(kind, method) {
  const expected = LOCAL_INFERENCE_OUR_METHOD_NAMES[kind];
  if (!expected) {
    return false;
  }
  const normalize = (value) => String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[\s_-]+/g, "");
  return normalize(method).includes(normalize(expected));
}

function displayModelTestMethodName(value) {
  if (value === null || value === undefined) {
    return value;
  }
  return JSON.parse(
    JSON.stringify(value).replaceAll("InfluenceAwareConstruct", "IAC"),
  );
}

function renderCheckboxOptions(container, options, selectedValues = []) {
  const validValues = new Set(options.map(([value]) => String(value)));
  const initialized = Boolean(
    container.querySelector("input.option-checkbox"),
  );
  const selected = initialized
    ? selectedCheckboxValues(container).filter(
      (value) => validValues.has(String(value)),
    )
    : selectedValues.filter(
      (value) => validValues.has(String(value)),
    );
  const signature = JSON.stringify([options, selected]);
  if (container.dataset.checkboxSignature === signature) {
    return;
  }
  container.replaceChildren();
  const selectedSet = new Set(selected.map(String));
  for (const [value, label] of options) {
    const option = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = value;
    checkbox.className = "option-checkbox";
    checkbox.checked = selectedSet.has(String(value));
    const text = document.createElement("span");
    text.className = "model-method-option-label";
    const year = modelTestMethodYear(value);
    text.textContent = year ? `${label}（${year}）` : label;
    const isOurMethod = isOurModelTestMethod(value);
    option.classList.toggle("our-method-option", isOurMethod);
    option.append(checkbox, text);
    if (isOurMethod) {
      option.append(createOurMethodBadge());
    }
    container.append(option);
  }
  container.dataset.checkboxSignature = signature;
}

function selectedCheckboxValues(container) {
  return [...container.querySelectorAll("input.option-checkbox:checked")]
    .map((checkbox) => checkbox.value);
}

function syncModelTestDatasets() {
  const anomalyProcesses = app.processCatalog.filter(
    (process) => (
      Number(process.id) === 1
      && process.detection_available !== false
    ),
  );
  fillSelectOptions(
    elements.anomalyTestDatasetSelect,
    anomalyProcesses.map((process) => ({
      value: process.id,
      label: `${process.name || "冲压"} · `
        + `${process.machine_count || process.num_machines || 0} 台设备`,
    })),
    elements.anomalyTestDatasetSelect.value || 1,
  );
  if (elements.anomalyTestDatasetSelect.value) {
    void loadAnomalyTestContext(
      Number(elements.anomalyTestDatasetSelect.value),
    ).catch((error) => {
      elements.anomalyTestModelName.textContent = "检测服务不可用";
      elements.anomalyTestModelArtifact.textContent = error.message;
    });
  }
  const hlsDatasets = app.datasetCatalog.filter(
    (dataset) => datasetFamily(dataset) === "brandimarte",
  );
  renderCheckboxOptions(
    elements.hlsTestDatasetOptions,
    hlsDatasets.map((dataset) => [dataset.id, datasetDisplayLabel(dataset)]),
    hlsDatasets.length ? [hlsDatasets[0].id] : [],
  );
  renderCheckboxOptions(
    elements.hlsTestMethodOptions,
    HLS_TEST_METHOD_OPTIONS,
    ["hls"],
  );

  const lnsDatasets = app.datasetCatalog.filter(
    (dataset) => datasetFamily(dataset) === "barnes",
  );
  renderCheckboxOptions(
    elements.lnsTestDatasetOptions,
    lnsDatasets.map((dataset) => [dataset.id, datasetDisplayLabel(dataset)]),
    lnsDatasets.length ? [lnsDatasets[0].id] : [],
  );
  renderCheckboxOptions(
    elements.lnsTestMethodOptions,
    LNS_TEST_METHOD_OPTIONS,
    ["lns"],
  );

  const iacDatasets = app.datasetCatalog.filter(
    (dataset) => datasetFamily(dataset) === "dauzere",
  );
  renderCheckboxOptions(
    elements.constructionDatasetOptions,
    iacDatasets.map((dataset) => [dataset.id, datasetDisplayLabel(dataset)]),
    iacDatasets.length ? [iacDatasets[0].id] : [],
  );
  renderCheckboxOptions(
    elements.constructionMethodOptions,
    IAC_TEST_METHOD_OPTIONS,
    ["InfluenceAwareConstruct"],
  );
}

async function loadConstructionMethods() {
  try {
    const response = await fetch("/api/construction/methods", {
      cache: "no-store",
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const result = await response.json();
    if (Array.isArray(result.methods) && result.methods.length > 0) {
      app.constructionMethods = [...result.methods];
    }
  } catch (error) {
    // Keep the static fallback list so model testing remains available.
  }
  syncModelTestDatasets();
}

function anomalyProcessMachineCount(processId) {
  const process = app.processCatalog.find(
    (item) => Number(item.id) === Number(processId),
  );
  return Math.max(
    1,
    Number(process?.machine_count || process?.num_machines || 1),
  );
}

function updateAnomalyMachineTimeRange() {
  const processId = Number(
    elements.anomalyTestDatasetSelect.value || 1
  );
  const context = app.anomalyContextByProcess.get(processId);
  const machineId = Number(elements.anomalyTestMachineSelect.value || 0);
  const machine = (context?.machines || []).find(
    (item) => Number(item.machine_id) === machineId,
  );
  const total = Number(machine?.T || 0);
  const maximum = total > 0 ? total - 1 : null;
  if (maximum !== null) {
    elements.anomalyTestTime.max = String(maximum);
    if (
      !Number.isFinite(Number(elements.anomalyTestTime.value))
      || Number(elements.anomalyTestTime.value) > maximum
    ) {
      elements.anomalyTestTime.value = String(Math.min(85, maximum));
    }
  } else {
    elements.anomalyTestTime.removeAttribute("max");
  }
  elements.anomalyTestTimeHint.textContent = total > 0
    ? `范围：0–${maximum} · 当前设备共 ${total} 个时间点`
    : "范围：0 至数据末尾 · 默认：85";
}

function renderAnomalyModelContract(meta, context) {
  const contract = meta.contract || {};
  const features = contract.features
    || (meta.selected_features || [])
      .map((feature) => feature.name)
      .filter(Boolean);
  const shape = contract.model_input_shape
    || [1, features.length, contract.window_size || "--"];
  const threshold = Number(
    meta.ml?.threshold ?? context?.threshold ?? 0
  );
  const stride = contract.step ?? meta.prediction_interval;
  const sample = contract.time_step
    ? `${contract.time_step} s`
    : contract.sample_rate
      ? `${contract.sample_rate} Hz`
      : "--";
  const legacy = meta.protocol === "legacy";

  elements.anomalyContractWindow.textContent =
    contract.window_size ? `${contract.window_size} 点` : "--";
  elements.anomalyContractHorizon.textContent =
    contract.prediction_horizon
      ? `${contract.prediction_horizon} 点`
      : "--";
  elements.anomalyContractStride.textContent =
    stride !== undefined ? `${stride}` : "--";
  elements.anomalyContractShape.textContent =
    Array.isArray(shape) ? shape.join(" × ") : String(shape);
  elements.anomalyContractSample.textContent = sample;
  elements.anomalyContractThreshold.textContent = threshold
    ? threshold.toFixed(6)
    : "--";
  elements.anomalyTestModelName.textContent = legacy
    ? "MetroPT CNN-LSTM"
    : (meta.ml?.model_name || "异常检测模型");
  elements.anomalyTestModelArtifact.textContent = legacy
    ? "metropt_model.pth · 冲压设备故障预测"
    : `${meta.service || "检测服务"} · ${meta.version || ""}`;
  elements.anomalyFeatureStrip.replaceChildren();
  for (const feature of features) {
    const chip = document.createElement("span");
    chip.className = "anomaly-feature-chip";
    chip.textContent = feature;
    elements.anomalyFeatureStrip.append(chip);
  }
}

async function loadAnomalyTestContext(processId, force = false) {
  processId = Number(processId || 1);
  let context = app.anomalyContextByProcess.get(processId);
  if (!context || force) {
    elements.anomalyTestModelName.textContent = "正在读取模型...";
    const responses = await Promise.all([
      fetch(`/api/detection/meta?process_id=${processId}`, {
        cache: "no-store",
      }),
      fetch(`/api/detection/machines?process_id=${processId}`, {
        cache: "no-store",
      }),
    ]);
    for (const response of responses) {
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
    }
    const [meta, machines] = await Promise.all(
      responses.map((response) => response.json()),
    );
    context = {
      meta,
      machines: machines.machines || [],
    };
    app.anomalyContextByProcess.set(processId, context);
  }

  renderAnomalyModelContract(context.meta, context);
  const machineLimit = anomalyProcessMachineCount(processId);
  const machineOptions = (context.machines || [])
    .filter((machine) => Number(machine.machine_id) < machineLimit)
    .map((machine) => ({
      value: machine.machine_id,
      label: `M${machine.machine_id} · ${machine.T || "--"} 个时间点`,
    }));
  fillSelectOptions(
    elements.anomalyTestMachineSelect,
    machineOptions,
    elements.anomalyTestMachineSelect.value || 0,
  );
  updateAnomalyMachineTimeRange();
}

async function runAnomalyModelTest() {
  const processId = Number(elements.anomalyTestDatasetSelect.value || 1);
  const predictionTimeValue = elements.anomalyTestTime.value;
  const predictionTime = predictionTimeValue === ""
    ? 85
    : Number(predictionTimeValue);
  const machineId = Number(
    elements.anomalyTestMachineSelect.value || 0
  );
  const maximumTime = elements.anomalyTestTime.max === ""
    ? null
    : Number(elements.anomalyTestTime.max);
  if (
    !Number.isInteger(predictionTime)
    || predictionTime < 0
    || (
      maximumTime !== null
      && predictionTime > maximumTime
    )
  ) {
    setModelTestStatus("参数无效", "failed");
    showModelTestResult(
      `测试时间点必须是 0–${maximumTime !== null
        ? maximumTime
        : "数据末尾"} 之间的整数。`,
    );
    return;
  }
  const processName = app.processCatalog.find(
    (process) => Number(process.id) === processId,
  )?.name || `工艺${processId}`;
  resetModelTestResult();
  elements.runAnomalyModelTestButton.disabled = true;
  setModelTestStatus("异常检测测试中", "running");
  showModelTestResult(`正在执行异常检测模型 · ${processName} ...`);
  try {
    const response = await fetch("/api/model-test/anomaly", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        process_id: processId,
        t: predictionTime,
        machine_id: machineId,
      }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    setModelTestStatus("测试完成", "finished");
    showAnomalyModelResult(result);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    clearHlsGantt();
    showModelTestResult(`异常检测模型测试失败：${error.message}`);
  } finally {
    elements.runAnomalyModelTestButton.disabled = false;
  }
}

function renderLocalInferenceResult(payload) {
  const result = payload.result || {};
  const predictions = Array.isArray(result.predictions)
    ? result.predictions
    : [];
  const first = predictions[0] || {};
  const control = first.control || {};
  const trueLabel = String(
    result.true_label
    || first.true_label
    || ""
  ).trim();
  const trueLabels = Array.isArray(result.true_labels)
    ? result.true_labels
      .map((value) => String(value || "").trim())
      .filter(Boolean)
    : (trueLabel ? [trueLabel] : []);
  const items = [
    { label: "测试样本", value: `#${reportCaseId(payload)}` },
    {
      label: "真实诊断",
      value: result.true_diagnosis || result.true_label || "--",
    },
    {
      label: "参考案例",
      value: control.caseID || "--",
    },
    {
      label: "严重等级",
      value: control.severityGrade || control.referenceGrade || "--",
    },
  ];
  for (const prediction of predictions) {
    const probability = Number(prediction.score);
    const topCandidates = (
      Array.isArray(prediction.top_k)
        ? prediction.top_k
        : []
    )
      .slice(0, 5)
      .map((candidate, index) => ({
        rank: Number(candidate.rank) || index + 1,
        label: String(candidate.label || candidate.code || "").trim(),
        diagnosis: candidate.diagnosis
          || candidate.name
          || candidate.label
          || "--",
        score: Number(candidate.score),
        isTrueLabel: typeof candidate.isTrueLabel === "boolean"
          ? candidate.isTrueLabel
          : trueLabels.includes(
            String(candidate.label || candidate.code || "").trim(),
          ),
      }))
      .sort((left, right) => left.rank - right.rank);
    if (topCandidates.length === 0) {
      const fallbackLabel = String(prediction.label || "").trim();
      topCandidates.push({
        rank: 1,
        label: fallbackLabel,
        diagnosis: prediction.diagnosis || prediction.label || "--",
        score: probability,
        isTrueLabel: trueLabels.includes(fallbackLabel),
      });
    }
    const backendTop1Hit = typeof prediction.top1_hit === "boolean"
      ? prediction.top1_hit
      : null;
    const backendTop5Hit = typeof prediction.top5_hit === "boolean"
      ? prediction.top5_hit
      : null;
    let hitStatus = null;
    if (backendTop1Hit !== null || backendTop5Hit !== null) {
      const top5Hit = backendTop5Hit ?? Boolean(backendTop1Hit);
      const top1Hit = backendTop1Hit ?? false;
      hitStatus = {
        text: top5Hit
          ? (top1Hit ? "Top-1 命中" : "Top-5 命中")
          : "Top-5 未命中",
        tone: top5Hit ? "passed" : "failed",
      };
    } else if (trueLabel) {
      const top1Hit = topCandidates.some((candidate) => (
        candidate.rank === 1 && candidate.isTrueLabel
      ));
      const top5Hit = topCandidates.some(
        (candidate) => candidate.isTrueLabel,
      );
      hitStatus = {
        text: top5Hit
          ? (top1Hit ? "Top-1 命中" : "Top-5 命中")
          : "Top-5 未命中",
        tone: top5Hit ? "passed" : "failed",
      };
    }
    const diagnosis = String(
      prediction.diagnosis || prediction.label || "--"
    );
    const valueText = Number.isFinite(probability)
      ? `${diagnosis} · ${(probability * 100).toFixed(2)}%`
      : diagnosis;
    const metrics = prediction.top1_display
      ? [{
        label: "Top1",
        value: String(prediction.top1_display),
      }]
      : [];
    items.push({
      label: modelMethodDisplayName(
        prediction.model_display_name
        || prediction.model_name
        || "本地模型",
      ),
      className: "local-inference-top5-card",
      topCandidates,
      ...(metrics.length > 0 ? { metrics } : {}),
      ...(hitStatus ? { status: hitStatus } : {}),
      value: valueText,
    });
  }
  renderModelTestSummary(items);
  showModelTestResult(payload);
  elements.modelTestRawDetails.open = false;
}

function reportCaseId(payload) {
  return payload.case_id
    ?? payload.result?.id
    ?? payload.result?.run_id
    ?? "--";
}

async function runLocalInferenceModelTest(kind, config = null) {
  const motor = !config && kind === "motor";
  const caseInput = config?.caseInput || (
    motor ? elements.motorTestCaseId : elements.screwTestCaseId
  );
  const modeInput = config
    ? config.modeSelect
    : (motor ? elements.motorTestMode : elements.screwTestMode);
  const impactInput = config
    ? config.impactSelect
    : (motor ? elements.motorTestImpact : elements.screwTestImpact);
  const button = config?.runButton || (
    motor
      ? elements.runMotorModelTestButton
      : elements.runScrewModelTestButton
  );
  const label = config?.label || (
    motor ? "电机异常诊断" : "拧螺丝异常诊断"
  );
  const maximum = Number(caseInput.max || (motor ? 768 : 1000));
  const caseId = Number(caseInput.value);
  if (
    !Number.isInteger(caseId)
    || caseId < 1
    || caseId > maximum
  ) {
    setModelTestStatus("参数无效", "failed");
    showModelTestResult(
      `测试样本编号必须是 1–${maximum} 之间的整数。`,
    );
    return;
  }
  resetModelTestResult();
  button.disabled = true;
  setModelTestStatus(`${label}推理中`, "running");
  showModelTestResult(
    `正在加载 ${label} 本地模型并推理样本 #${caseId} ...`,
  );
  try {
    const body = {
      case_id: caseId,
    };
    if (modeInput) {
      body.mode = modeInput.value || "control";
    }
    if (impactInput) {
      body.impact = impactInput.value || null;
    }
    const response = await fetch(`/api/model-test/${kind}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    setModelTestStatus("测试完成", "finished");
    renderLocalInferenceResult(result);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    showModelTestResult(`${label}测试失败：${error.message}`);
  } finally {
    button.disabled = false;
  }
}

function renderLocalInferenceAccuracyChart(payload) {
  const methods = payload.result?.methods || [];
  const kind = localInferenceTestKind(payload);
  const ourMethodName = LOCAL_INFERENCE_OUR_METHOD_NAMES[kind];
  const completeDiagnosisMode =
    payload.result?.metric_mode
    === "complete_diagnosis_top5_full_coverage";
  if (!window.echarts || methods.length === 0) {
    return;
  }
  clearLocalInferenceChart();
  elements.localInferenceVisualization.classList.remove("hidden");
  elements.localInferenceChartTitle.replaceChildren(
    document.createTextNode(
      `${payload.model_name || ourMethodName || "本地模型"} · `
      + (completeDiagnosisMode
        ? "完整诊断与 Top5 全覆盖"
        : "完整测试集准确率"),
    ),
  );
  if (ourMethodName) {
    elements.localInferenceChartTitle.append(createOurMethodBadge());
  }
  const methodNames = methods.map((item) => (
    item.display_name || item.name || "模型"
  ));
  const labels = methodNames.map(modelMethodDisplayName);
  const ourMethodFlags = methodNames.map((name) => (
    isOurLocalInferenceMethod(kind, name)
  ));
  const top1 = methods.map((item, index) => ({
    value: Number(
      completeDiagnosisMode
        ? item.diagnosis_accuracy
        : item.top1_accuracy || 0
    ),
    itemStyle: {
      color: item.passed ? "#32cfc4" : "#4a9fff",
      borderColor: ourMethodFlags[index] ? "#a96500" : "transparent",
      borderWidth: ourMethodFlags[index] ? 4 : 0,
    },
  }));
  const top5 = methods.map((item, index) => ({
    value: Number(
      completeDiagnosisMode
        ? item.top5_full_coverage
        : item.top5_accuracy || 0
    ),
    itemStyle: {
      color: item.passed ? "#75e0a6" : "#8d9eb5",
      borderColor: ourMethodFlags[index] ? "#a96500" : "transparent",
      borderWidth: ourMethodFlags[index] ? 4 : 0,
    },
  }));
  const chart = window.echarts.init(
    elements.localInferenceAccuracyChart,
  );
  app.localInferenceAccuracyChartInstance = chart;
  chart.setOption({
    animationDuration: 500,
    color: ["#32cfc4", "#75e0a6"],
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: "rgba(255, 255, 255, 0.98)",
      borderColor: "rgba(8, 127, 140, 0.28)",
      textStyle: {
        color: "#17313d",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      valueFormatter: (value) => `${Number(value).toFixed(2)}%`,
    },
    legend: {
      top: 8,
      right: 18,
      textStyle: {
        color: "#355563",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      data: completeDiagnosisMode
        ? ["完整诊断", "Top5 全覆盖"]
        : ["Top-1", "Top-5"],
    },
    grid: {
      top: 68,
      right: 30,
      bottom: 92,
      left: 68,
    },
    xAxis: {
      type: "category",
      data: labels,
      axisLabel: {
        color: "#355563",
        interval: 0,
        fontSize: (11 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
        formatter: (label, index) => (
          ourMethodFlags[index]
            ? `{ourMethod|${label}}\n{ourMethodBadge|${OUR_MODEL_TEST_METHOD_BADGE}}`
            : label
        ),
        rich: {
          ourMethod: {
            color: "#a96500",
            fontSize: (11 * MODEL_TEST_CHART_FONT_SCALE),
            fontWeight: 800,
            lineHeight: (11 * MODEL_TEST_CHART_FONT_SCALE * 1.35),
            align: "center",
          },
          ourMethodBadge: {
            color: "#ffffff",
            backgroundColor: "#a96500",
            borderRadius: 5,
            padding: [3, 6],
            fontSize: (8 * MODEL_TEST_CHART_FONT_SCALE),
            fontWeight: 800,
            lineHeight: (10 * MODEL_TEST_CHART_FONT_SCALE),
            align: "center",
          },
        },
      },
      axisLine: { lineStyle: { color: "rgba(32,72,92,0.22)" } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      name: "准确率（%）",
      nameTextStyle: {
        color: "#355563",
        fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 700,
      },
      axisLabel: {
        color: "#355563",
        formatter: "{value}%",
        fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
        fontWeight: 600,
      },
      splitLine: {
        lineStyle: { color: "rgba(32,72,92,0.10)" },
      },
    },
    series: [
      {
        name: completeDiagnosisMode ? "完整诊断" : "Top-1",
        type: "bar",
        data: top1,
        barMaxWidth: 38,
        itemStyle: { borderRadius: [5, 5, 0, 0] },
        label: {
          show: true,
          position: "top",
          color: "#17313d",
          fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
          fontWeight: 700,
          formatter: ({ value }) => `${Number(value).toFixed(2)}%`,
        },
        markLine: {
          silent: true,
          symbol: "none",
          lineStyle: { type: "dashed", color: "#f5c451" },
          label: {
            color: "#f5c451",
            position: "insideStartTop",
            fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
            fontWeight: 700,
            formatter: completeDiagnosisMode
              ? "完整诊断目标 75%"
              : "Top-1 目标 75%",
          },
          data: [{ yAxis: 75 }],
        },
      },
      {
        name: completeDiagnosisMode ? "Top5 全覆盖" : "Top-5",
        type: "bar",
        data: top5,
        barMaxWidth: 38,
        itemStyle: { borderRadius: [5, 5, 0, 0] },
        label: {
          show: true,
          position: "top",
          color: "#17313d",
          fontSize: (10 * MODEL_TEST_CHART_FONT_SCALE),
          fontWeight: 700,
          formatter: ({ value }) => `${Number(value).toFixed(2)}%`,
        },
        markLine: {
          silent: true,
          symbol: "none",
          lineStyle: { type: "dashed", color: "#ff8d76" },
          label: {
            color: "#ff8d76",
            position: "insideStartTop",
            fontSize: (9 * MODEL_TEST_CHART_FONT_SCALE),
            fontWeight: 700,
            formatter: completeDiagnosisMode
              ? "Top5 全覆盖目标 95%"
              : "Top-5 目标 95%",
          },
          data: [{ yAxis: 95 }],
        },
      },
    ],
  });
  chart.resize();
}

function renderLocalInferenceSuiteResult(payload) {
  const result = payload.result || {};
  const methods = Array.isArray(result.methods) ? result.methods : [];
  const kind = localInferenceTestKind(payload);
  const completeDiagnosisMode =
    result.metric_mode === "complete_diagnosis_top5_full_coverage";
  const items = [
    {
      label: "完整测试样本",
      value: String(result.sample_count ?? "--"),
    },
    {
      label: result.seed_label || "训练种子",
      value: String(result.seed ?? "--"),
    },
    ...(result.condition ? [{
      label: "测试条件",
      value: String(result.condition).toUpperCase(),
    }] : []),
    {
      label: "达标目标",
      metrics: [
        {
          label: completeDiagnosisMode ? "完整诊断" : "Top-1",
          value: `≥${
            completeDiagnosisMode
              ? result.targets?.diagnosis_percent ?? 75
              : result.targets?.top1_percent ?? 75
          }%`,
        },
        {
          label: completeDiagnosisMode
            ? "Top5 全覆盖"
            : "Top-5",
          value: `≥${
            completeDiagnosisMode
              ? result.targets?.top5_full_coverage_percent ?? 95
              : result.targets?.top5_percent ?? 95
          }%`,
        },
      ],
    },
  ];
  for (const method of methods) {
    const methodName = method.display_name || method.name || "模型";
    const methodIsOurs = isOurLocalInferenceMethod(kind, methodName);
    items.push({
      label: modelMethodDisplayName(methodName),
      ...(methodIsOurs ? {
        badge: OUR_MODEL_TEST_METHOD_BADGE,
        highlight: true,
      } : {}),
      metrics: [
        {
          label: completeDiagnosisMode ? "完整诊断" : "Top-1",
          value: `${Number(
            completeDiagnosisMode
              ? method.diagnosis_accuracy
              : method.top1_accuracy || 0
          ).toFixed(2)}%`,
        },
        {
          label: completeDiagnosisMode
            ? "Top5 全覆盖"
            : "Top-5",
          value: `${Number(
            completeDiagnosisMode
              ? method.top5_full_coverage
              : method.top5_accuracy || 0
          ).toFixed(2)}%`,
        },
      ],
      status: {
        text: method.passed ? "达标" : "未达标",
        tone: method.passed ? "passed" : "failed",
      },
    });
  }
  renderModelTestSummary(items);
  renderLocalInferenceAccuracyChart(payload);
  showModelTestResult(payload);
  elements.modelTestRawDetails.open = false;
}

async function runLocalInferenceSuiteTest(kind, config = null) {
  const suiteButton = config?.suiteButton || (
    kind === "motor"
      ? elements.runMotorSuiteTestButton
      : elements.runScrewSuiteTestButton
  );
  if (!suiteButton) {
    return;
  }
  const singleButton = config?.runButton || (
    kind === "motor"
      ? elements.runMotorModelTestButton
      : elements.runScrewModelTestButton
  );
  const label = config?.label || (
    kind === "motor" ? "电机异常诊断" : "拧螺丝异常诊断"
  );
  resetModelTestResult();
  suiteButton.disabled = true;
  if (singleButton) {
    singleButton.disabled = true;
  }
  setModelTestStatus("完整集测试中", "running");
  showModelTestResult(`正在运行 ${label} 完整测试集，请稍候...`);
  try {
    const response = await fetch(`/api/model-test/${kind}/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const payload = await response.json();
    if (!response.ok || !payload.success) {
      throw new Error(payload.error || `HTTP ${response.status}`);
    }
    setModelTestStatus("测试完成", "finished");
    renderLocalInferenceSuiteResult(payload);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    showModelTestResult(`${label}完整集测试失败：${error.message}`);
  } finally {
    suiteButton.disabled = false;
    if (singleButton) {
      singleButton.disabled = false;
    }
  }
}

async function requestModelTestBatch(suite, tasks, label) {
  const response = await fetch("/api/model-test/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ suite, tasks }),
  });
  const payload = await response.json();
  if (!response.ok || !payload.success) {
    const failureDetails = (payload.results || [])
      .filter((result) => !result.success)
      .map((result) => (
        `${result.method || "未知方法"} / `
        + `${result.dataset_id || "未知数据集"}：${result.error || "失败"}`
      ));
    throw new Error(
      failureDetails.join("；")
      || payload.error
      || `HTTP ${response.status}`,
    );
  }
  const allResults = payload.results || [];
  const results = allResults.filter(
    (result) => result.success,
  );
  if (results.length === 0) {
    throw new Error(`${label}没有返回有效测试结果。`);
  }
  if (payload.failed_jobs > 0 || payload.incomplete_groups > 0) {
    const failedDetails = allResults
      .filter((result) => !result.success)
      .slice(0, 8)
      .map((result) => (
        `${result.method || "未知方法"} / `
        + `${result.dataset_id || "未知数据集"}：`
        + `${result.error || "运行失败"}`
      ));
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `${label}完成 ${payload.completed_jobs} 组，`
      + `${payload.failed_jobs} 组失败`
      + (
        payload.incomplete_groups > 0
          ? `，${payload.incomplete_groups} 组未完成运行。`
          : "。"
      )
      + (
        failedDetails.length > 0
          ? ` ${failedDetails.join("；")}`
          : " 失败详情已写入本地运行结果。"
      );
  }
  return { payload, results };
}

async function runHlsModelTest() {
  const datasetIds = selectedCheckboxValues(elements.hlsTestDatasetOptions);
  const methods = selectedCheckboxValues(elements.hlsTestMethodOptions);
  if (datasetIds.length === 0 || methods.length === 0) {
    setModelTestStatus("参数无效", "failed");
    showModelTestResult("请至少选择一个方法和一个数据集。");
    return;
  }
  resetModelTestResult();
  elements.runHlsModelTestButton.disabled = true;
  setModelTestStatus("批量测试中", "running");
  showModelTestResult(
    `正在执行 ${methods.length} 个方法 × ${datasetIds.length} 个数据集`
      + " × 每方法每实例 1 次运行 ...",
  );
  try {
    const tasks = datasetIds.flatMap((datasetId) => (
      methods.map((method) => ({
        dataset_id: datasetId,
        method,
        options: {
          seed: HLS_MODEL_TEST_FIXED_SEED,
          total_time_seconds: Number(elements.hlsTestTime.value || 60),
          search_mode: Number(elements.hlsTestSearchMode.value || 0.75),
          random_strategy: Number(
            elements.hlsTestRandomStrategy.value || 0.3
          ),
          max_repeat_count: Number(
            elements.hlsTestMaxRepeat.value || 100000
          ),
          max_iter_count: method === "nsga2"
            ? 120
            : Number(elements.hlsTestMaxIter.value || 200),
          population_size: method === "nsga2"
            ? 48
            : Number(elements.hlsTestPopulation.value || 96),
          tabu_length: Number(elements.hlsTestTabuLength.value || 60),
        },
      }))
    ));
    const { payload, results } = await requestModelTestBatch(
      "hls",
      tasks,
      "HLS",
    );
    setModelTestStatus(
      payload.partial_failure
        ? "部分完成"
        : `测试完成 · 并行 ${payload.parallel_workers || 1}`,
      payload.partial_failure ? "failed" : "finished",
    );
    showBatchModelTestResult(results, "HLS", payload);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    clearHlsGantt();
    showModelTestResult(`HLS 批量测试失败：${error.message}`);
  } finally {
    elements.runHlsModelTestButton.disabled = false;
  }
}

async function runLnsModelTest() {
  const datasetIds = selectedCheckboxValues(elements.lnsTestDatasetOptions);
  const methods = selectedCheckboxValues(elements.lnsTestMethodOptions);
  const totalTime = Number(elements.lnsTestTime.value || 120);
  if (datasetIds.length === 0 || methods.length === 0) {
    setModelTestStatus("参数无效", "failed");
    showModelTestResult("请至少选择一个方法和一个数据集。");
    return;
  }
  resetModelTestResult();
  elements.runLnsModelTestButton.disabled = true;
  setModelTestStatus("批量测试中", "running");
  showModelTestResult(
    `正在执行 ${methods.length} 个方法 × ${datasetIds.length} 个数据集 ...`,
  );
  try {
    const tasks = datasetIds.flatMap((datasetId) => (
      methods.map((method) => {
        const options = {};
        if (method === "nco") {
          options.timeout = totalTime;
          options.num_candidates = 50;
          options.seed = LNS_MODEL_TEST_FIXED_SEED;
        } else {
          options.timeout = totalTime;
          options.seed = LNS_MODEL_TEST_FIXED_SEED;
        }
        if (["nsga2", "nsga3"].includes(method)) {
          options.seed = LNS_MODEL_TEST_FIXED_SEED;
        }
        return {
          dataset_id: datasetId,
          process_id: 1,
          method,
          options,
        };
      })
    ));
    const { payload, results } = await requestModelTestBatch(
      "lns",
      tasks,
      "LNS",
    );
    setModelTestStatus(
      payload.partial_failure
        ? "部分完成"
        : `测试完成 · 并行 ${payload.parallel_workers || 1}`,
      payload.partial_failure ? "failed" : "finished",
    );
    showBatchModelTestResult(results, "LNS", payload);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    clearHlsGantt();
    showModelTestResult(`LNS 批量测试失败：${error.message}`);
  } finally {
    elements.runLnsModelTestButton.disabled = false;
  }
}

async function runConstructionModelTest() {
  const datasetIds = selectedCheckboxValues(elements.constructionDatasetOptions);
  const methods = selectedCheckboxValues(elements.constructionMethodOptions);
  const processId = 1;
  const processLabel = "冲压";
  if (datasetIds.length === 0 || methods.length === 0) {
    setModelTestStatus("参数无效", "failed");
    showModelTestResult("请至少选择一个方法和一个数据集。");
    return;
  }
  resetModelTestResult();
  elements.runConstructionModelTestButton.disabled = true;
  setModelTestStatus("批量测试中", "running");
  showModelTestResult(
    `正在执行 ${methods.length} 个方法 × ${datasetIds.length} 个数据集 ...`,
  );
  try {
    const tasks = datasetIds.flatMap((datasetId) => (
      methods.map((method) => ({
        dataset_id: datasetId,
        process_id: processId,
        method,
        options: {},
      }))
    ));
    const { payload, results } = await requestModelTestBatch(
      "construction",
      tasks,
      "IAC",
    );
    setModelTestStatus(
      payload.partial_failure
        ? "部分完成"
        : `测试完成 · 并行 ${payload.parallel_workers || 1}`,
      payload.partial_failure ? "failed" : "finished",
    );
    showBatchModelTestResult(results, "IAC", payload);
  } catch (error) {
    setModelTestStatus("测试失败", "failed");
    renderModelTestSummary([]);
    clearHlsGantt();
    showModelTestResult(`IAC 批量测试失败：${error.message}`);
  } finally {
    elements.runConstructionModelTestButton.disabled = false;
  }
}

function currentProcessDefinition() {
  return app.processCatalog.find(
    (process) => Number(process.id) === Number(app.activeProcessId),
  ) || app.processCatalog[0] || {
    id: 1,
    name: "冲压",
    machine_count: Number(
      app.datasetCatalog.find(
        (dataset) => dataset.id === elements.datasetSelect.value,
      )?.num_machines || 1,
    ),
    machine_offset: 0,
    detection_start_t: 0,
  };
}

function renderProcessTabs() {
  if (app.processCatalog.length === 0) {
    return;
  }
  elements.processTabs.replaceChildren();
  app.processTabButtons.clear();
  for (const process of app.processCatalog) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.processId = String(process.id);
    button.className =
      `process-tab${Number(process.id) === Number(app.activeProcessId) ? " active" : ""}`;
    button.textContent = `${process.name || `工艺${process.id}`}`;
    const count = document.createElement("small");
    count.textContent = `M${process.machine_count || 0}`;
    button.append(count);
    const alertIndicators = document.createElement("span");
    alertIndicators.className = "process-alert-indicators";
    const materialAlert = document.createElement("span");
    materialAlert.className = "process-alert-pill material-alert-pill";
    materialAlert.hidden = true;
    const machineAlert = document.createElement("span");
    machineAlert.className = "process-alert-pill machine-alert-pill";
    machineAlert.hidden = true;
    alertIndicators.append(materialAlert, machineAlert);
    button.append(alertIndicators);
    button.addEventListener("click", () => setActiveProcess(process.id));
    elements.processTabs.append(button);
    app.processTabButtons.set(String(process.id), {
      button,
      materialAlert,
      machineAlert,
    });
  }
  refreshProcessTabAlerts();
}

function refreshProcessTabAlerts() {
  if (app.processTabButtons.size === 0) {
    return;
  }
  const materialMachinesByStage = new Map();
  for (const interval of app.materialAnomalyIntervals.values()) {
    if (interval.completed || app.currentTime < interval.start) {
      continue;
    }
    const stageId = String(interval.stageId);
    if (!materialMachinesByStage.has(stageId)) {
      materialMachinesByStage.set(stageId, new Set());
    }
    materialMachinesByStage.get(stageId).add(interval.machineId);
  }

  for (const process of app.processCatalog) {
    const processId = String(process.id);
    const entry = app.processTabButtons.get(processId);
    if (!entry) {
      continue;
    }
    const materialCount =
      materialMachinesByStage.get(processId)?.size || 0;
    const machineStates =
      app.processMachineStates.get(processId) || [];
    const machineCount = machineStates.filter(
      (machine) => (
        Boolean(machine.anomaly_type)
        || ["failed", "repairing", "degraded"].includes(machine.status)
      ),
    ).length;
    const hasMaterialAlert = materialCount > 0;
    const hasMachineAlert = machineCount > 0;

    entry.button.classList.toggle("material-alert", hasMaterialAlert);
    entry.button.classList.toggle("machine-alert", hasMachineAlert);
    entry.button.classList.toggle(
      "has-process-alert",
      hasMaterialAlert || hasMachineAlert,
    );
    entry.materialAlert.hidden = !hasMaterialAlert;
    entry.materialAlert.textContent = `物料 ${materialCount}`;
    entry.machineAlert.hidden = !hasMachineAlert;
    entry.machineAlert.textContent = `设备 ${machineCount}`;

    const details = [
      hasMaterialAlert ? `活动物料异常 ${materialCount} 台` : "",
      hasMachineAlert ? `活动设备异常 ${machineCount} 台` : "",
    ].filter(Boolean);
    entry.button.title = details.length
      ? `${process.name || `工艺${process.id}`} / ${details.join(" / ")}`
      : `${process.name || `工艺${process.id}`}`;
  }
}

function syncProcessCatalog(processes) {
  if (!Array.isArray(processes) || processes.length === 0) {
    return;
  }
  app.processCatalog = [...processes].sort(
    (left, right) => Number(left.id) - Number(right.id),
  );
  if (!app.processCatalog.some(
    (process) => Number(process.id) === Number(app.activeProcessId),
  )) {
    app.activeProcessId = Number(app.processCatalog[0].id);
  }
  const signature = JSON.stringify(
    app.processCatalog.map((process) => [
      process.id,
      process.name,
      process.machine_count,
      process.machine_offset,
      process.detection_start_t,
      process.detection_available,
    ]),
  );
  if (signature !== app.processCatalogSignature) {
    app.processCatalogSignature = signature;
    renderProcessTabs();
  }
  syncModelTestDatasets();
}

function resetTimelineForProcess() {
  app.lanes.clear();
  app.bars.clear();
  app.transportSegments.clear();
  app.nextOperationStart.clear();
  app.pendingSignatures.clear();
  app.transportPlanSignature = null;
  app.lastPendingQueueRenderAt = 0;
  elements.machineLanes.replaceChildren();
}

function renderActiveProcessSchedule() {
  if (!app.latestSnapshot) {
    return;
  }
  const processId = String(app.activeProcessId);
  const plan = app.processPlans.get(processId)
    || app.latestSnapshot.plan
    || [];
  const machineStates = app.processMachineStates.get(processId)
    || app.latestSnapshot.machine_states
    || [];
  resetTimelineForProcess();
  app.machineStates = machineStates;
  renderPlan(plan);
  updateMachineStates(machineStates);
  renderPendingQueues(plan, app.serverTime, true);
  refreshMaterialAnomalyLanes(app.currentTime);
  renderAxis();
  renderPlayhead();
}

function setActiveProcess(processId) {
  const normalizedId = Number(processId);
  if (normalizedId === Number(app.activeProcessId)) {
    return;
  }
  app.activeProcessId = normalizedId;
  renderProcessTabs();
  updateReoptimizeButtonText();
  renderActiveProcessSchedule();
  if (!elements.machineBoardView.classList.contains("hidden")) {
    clearDetectionStream();
    syncDetectionWithSimulation(app.status);
  } else if (
    !elements.materialBoardView.classList.contains("hidden")
  ) {
    renderMaterialInventoryBoard();
  }
  window.KGPanel?.onProcessChanged?.(normalizedId);
}

function enableTimelineWheelScroll() {
  elements.timelineBody.addEventListener(
    "wheel",
    (event) => {
      const maxScroll =
        elements.timelineBody.scrollHeight
        - elements.timelineBody.clientHeight;
      if (maxScroll <= 0 || event.ctrlKey) {
        return;
      }
      event.preventDefault();
      elements.timelineBody.scrollTop = Math.max(
        0,
        Math.min(maxScroll, elements.timelineBody.scrollTop + event.deltaY),
      );
    },
    { passive: false },
  );
}

function ensureLane(machineId) {
  if (app.lanes.has(machineId)) {
    return app.lanes.get(machineId);
  }

  const lane = document.createElement("div");
  lane.className = "machine-lane";
  const process = currentProcessDefinition();
  const localMachineId = Math.max(
    1,
    Number(machineId) - Number(process.machine_offset || 0) + 1,
  );

  const label = document.createElement("div");
  label.className = "machine-label";
  label.innerHTML = `
    <strong>${formatMachineDisplayId(localMachineId)}</strong>
    <span class="machine-status-text"></span>
    <span class="material-alert-badge" hidden>缺料</span>
    <span class="machine-alert-badge" hidden>设备异常</span>
  `;
  label.title =
    `${process.name || "工艺"} / 全局机器 ${machineId}`;

  const track = document.createElement("div");
  track.className = "machine-lane-track";
  const pendingQueue = document.createElement("div");
  pendingQueue.className = "pending-queue";
  lane.append(label, track, pendingQueue);

  const nextMachineId = [...app.lanes.keys()]
    .filter((id) => id > machineId)
    .sort((left, right) => left - right)[0];
  if (nextMachineId === undefined) {
    elements.machineLanes.append(lane);
  } else {
    elements.machineLanes.insertBefore(
      lane,
      app.lanes.get(nextMachineId).lane,
    );
  }

  const entry = {
    lane,
    label,
    track,
    pendingQueue,
    status: label.querySelector(".machine-status-text"),
    materialAlert: label.querySelector(".material-alert-badge"),
    machineAlert: label.querySelector(".machine-alert-badge"),
  };
  app.lanes.set(machineId, entry);
  return entry;
}

function ensureBar(operation) {
  const key = operationKey(operation.job_id, operation.operation_id);
  let bar = app.bars.get(key);
  const lane = ensureLane(operation.machine_id);
  if (!bar) {
    bar = document.createElement("div");
    bar.className = "operation-bar";
    bar.style.setProperty("--bar-hue", jobHue(operation.job_id));
    bar.dataset.key = key;
    bar.dataset.start = operation.start_time;
    bar.dataset.end = operation.end_time;
    bar.dataset.machine = operation.machine_id;
    bar.textContent = operationDisplayName(operation);
    bar.title =
      `${operationDisplayTitle(operation)} / `
      + `M${operation.machine_id} / ${operation.start_time}-${operation.end_time}`;
    lane.track.append(bar);
    app.bars.set(key, bar);
  }
  positionBar(bar);
  return bar;
}

function positionBar(bar) {
  const start = Number(bar.dataset.start);
  const end = Number(bar.dataset.end);
  const startOffset = start - app.currentTime;
  const endOffset = end - app.currentTime;
  const halfSpan = app.visibleSpan / 2;
  const outside = endOffset < -halfSpan || startOffset > halfSpan;
  bar.hidden = outside;
  if (outside) {
    return;
  }

  const left = 50 + (startOffset / app.visibleSpan) * 100;
  const actualWidth = ((end - start) / app.visibleSpan) * 100;
  const nextStart = app.nextOperationStart.get(bar.dataset.key);
  const availableWidth = nextStart === undefined
    ? Number.POSITIVE_INFINITY
    : ((nextStart - start) / app.visibleSpan) * 100;
  const width = Math.max(
    actualWidth,
    Math.min(2.8, Math.max(0, availableWidth)),
  );
  const leftValue = `${left}%`;
  const widthValue = `${width}%`;
  if (bar.style.left !== leftValue) {
    bar.style.left = leftValue;
  }
  if (bar.style.width !== widthValue) {
    bar.style.width = widthValue;
  }
}

function ensureTransportSegment(operation, segmentData, index) {
  const key = [
    operationKey(operation.job_id, operation.operation_id),
    index,
  ].join("-");
  let segment = app.transportSegments.get(key);
  const lane = ensureLane(segmentData.target_machine);
  if (!segment) {
    segment = document.createElement("div");
    segment.className = "transport-segment";
    app.transportSegments.set(key, segment);
  }

  if (segment.parentElement !== lane.track) {
    lane.track.append(segment);
  }
  segment.dataset.start = segmentData.transport_start;
  segment.dataset.end = segmentData.transport_end;
  segment.dataset.sourceMachine = segmentData.source_machine;
  segment.dataset.targetMachine = segmentData.target_machine;
  segment.style.setProperty("--bar-hue", jobHue(operation.job_id));
  segment.textContent =
    `M${segmentData.source_machine}→M${segmentData.target_machine}`;
  segment.title =
    `机器间运输：M${segmentData.source_machine} → `
    + `M${segmentData.target_machine} / `
    + `运输时间 ${segmentData.transport_time} / `
    + `运输能耗 ${segmentData.transport_energy} / `
    + `目标机器等待 ${operation.waiting_time}`;
  return segment;
}

function syncTransportPlan(plan) {
  const signature = (plan || [])
    .flatMap((operation) => (
      (operation.transport_segments || []).map((segment, index) => [
        operation.job_id,
        operation.operation_id,
        index,
        segment.source_machine,
        segment.target_machine,
        segment.transport_start,
        segment.transport_end,
        segment.transport_time,
        segment.completed,
      ].join(":"))
    ))
    .join("|");
  if (signature === app.transportPlanSignature) {
    return;
  }
  app.transportPlanSignature = signature;
  const desiredKeys = new Set();
  for (const operation of plan || []) {
    const segments = Array.isArray(operation.transport_segments)
      ? operation.transport_segments
      : [];
    for (const [index, segmentData] of segments.entries()) {
      const key = [
        operationKey(operation.job_id, operation.operation_id),
        index,
      ].join("-");
      desiredKeys.add(key);
      ensureTransportSegment(operation, segmentData, index);
    }
  }
  for (const [key, segment] of app.transportSegments.entries()) {
    if (!desiredKeys.has(key)) {
      segment.remove();
      app.transportSegments.delete(key);
    }
  }
}

function positionTransportSegment(segment) {
  const start = Number(segment.dataset.start);
  const end = Number(segment.dataset.end);
  if (app.currentTime < start) {
    segment.hidden = true;
    return;
  }

  const startOffset = start - app.currentTime;
  const endOffset = end - app.currentTime;
  const halfSpan = app.visibleSpan / 2;
  const outside = endOffset < -halfSpan || startOffset > halfSpan;
  segment.hidden = outside;
  if (outside) {
    return;
  }

  const left = 50 + (startOffset / app.visibleSpan) * 100;
  const width = Math.max(0.6, ((end - start) / app.visibleSpan) * 100);
  const leftValue = `${left}%`;
  const widthValue = `${width}%`;
  if (segment.style.left !== leftValue) {
    segment.style.left = leftValue;
  }
  if (segment.style.width !== widthValue) {
    segment.style.width = widthValue;
  }
  const isActive = app.currentTime >= start && app.currentTime < end;
  const isCompleted = app.currentTime >= end;
  if (segment.classList.contains("active") !== isActive) {
    segment.classList.toggle("active", isActive);
  }
  if (segment.classList.contains("completed") !== isCompleted) {
    segment.classList.toggle("completed", isCompleted);
  }
}

function refreshTransportSegments(currentTime) {
  app.currentTime = currentTime;
  for (const segment of app.transportSegments.values()) {
    positionTransportSegment(segment);
  }
}

function materialAnomalyOperationKey(event) {
  return [
    event.machine_id,
    event.job_id,
    event.operation_id,
    event.stage_id ?? 1,
  ].join(":");
}

function materialAnomalyMachineLabel(machineId) {
  const process = currentProcessDefinition();
  const localMachineId = Math.max(
    1,
    Number(machineId) - Number(process.machine_offset || 0) + 1,
  );
  return `M${String(localMachineId).padStart(2, "0")}`;
}

function handleMaterialAnomalyEvent(event) {
  const operationKey = materialAnomalyOperationKey(event);
  if (event.type === "MaterialReplenishmentEvent") {
    const start = Number(event.timestamp);
    const leadTime = Number(event.lead_time || 0);
    const interval = {
      key: `material-${event.id}`,
      eventId: event.id,
      machineId: Number(event.machine_id),
      jobId: Number(event.job_id),
      operationId: Number(event.operation_id),
      stageId: Number(event.stage_id ?? 1),
      start,
      end: leadTime > 0 ? start + leadTime : null,
      shortageMaterials: event.shortage_materials || {},
      replenishmentMaterials: event.replenishment_materials || {},
      completed: false,
    };
    app.materialAnomalyIntervals.set(interval.key, interval);
    app.pendingMaterialAnomalyEvents.set(String(event.id), interval);
    app.pendingMaterialAnomalyOperations.set(operationKey, interval);
    updateHorizon(interval.end ?? start);
    return;
  }

  if (event.type !== "MaterialRecoveryEvent") {
    return;
  }
  const pendingEventKey = event.replenishment_event_id === undefined
    ? ""
    : String(event.replenishment_event_id);
  const interval =
    app.pendingMaterialAnomalyEvents.get(pendingEventKey)
    || app.pendingMaterialAnomalyOperations.get(operationKey);
  if (!interval) {
    return;
  }
  interval.end = Number(event.timestamp);
  interval.completed = true;
  interval.recoveryEventId = event.id;
  app.pendingMaterialAnomalyEvents.delete(String(interval.eventId));
  app.pendingMaterialAnomalyOperations.delete(operationKey);
}

function materialAnomalyTitle(interval) {
  const shortage = formatMaterialEventMap(interval.shortageMaterials);
  const replenishment = formatMaterialEventMap(
    interval.replenishmentMaterials,
  );
  const endText = interval.completed
    ? `恢复于 T+${formatTime(interval.end)}`
    : interval.end === null
      ? "等待恢复事件"
      : `预计 T+${formatTime(interval.end)} 恢复`;
  return [
    "物料异常",
    `作业 ${interval.jobId}`,
    materialAnomalyMachineLabel(interval.machineId),
    `开始于 T+${formatTime(interval.start)} / ${endText}`,
    shortage ? `缺口 ${shortage}` : "",
    replenishment ? `待补 ${replenishment}` : "",
  ].filter(Boolean).join(" / ");
}

function refreshMaterialAnomalyLanes(currentTime) {
  app.currentTime = currentTime;
  const activeStage = String(app.activeProcessId);
  const activeByMachine = new Map();
  for (const interval of app.materialAnomalyIntervals.values()) {
    if (
      String(interval.stageId) !== activeStage
      || interval.completed
      || app.currentTime < interval.start
    ) {
      continue;
    }
    const current = activeByMachine.get(interval.machineId);
    if (!current || interval.start > current.start) {
      activeByMachine.set(interval.machineId, interval);
    }
  }

  for (const [machineId, lane] of app.lanes.entries()) {
    const interval = activeByMachine.get(machineId);
    lane.lane.classList.toggle(
      "has-active-material-anomaly",
      Boolean(interval),
    );
    lane.materialAlert.hidden = !interval;
    if (interval) {
      lane.materialAlert.title = materialAnomalyTitle(interval);
      lane.lane.dataset.materialAnomalyStart = interval.start;
    } else {
      lane.materialAlert.removeAttribute("title");
      delete lane.lane.dataset.materialAnomalyStart;
    }
  }
}

function renderPlan(plan) {
  app.nextOperationStart.clear();
  const machinePlans = new Map();
  for (const operation of plan || []) {
    if (!machinePlans.has(operation.machine_id)) {
      machinePlans.set(operation.machine_id, []);
    }
    machinePlans.get(operation.machine_id).push(operation);
  }
  for (const operations of machinePlans.values()) {
    operations.sort((left, right) => left.start_time - right.start_time);
    for (let index = 0; index < operations.length - 1; index += 1) {
      const operation = operations[index];
      const nextOperation = operations[index + 1];
      app.nextOperationStart.set(
        operationKey(operation.job_id, operation.operation_id),
        nextOperation.start_time,
      );
    }
  }
  for (const operation of plan || []) {
    if (TIMELINE_OPERATION_STATUSES.has(operation.status)) {
      ensureBar(operation);
    }
  }
  syncTransportPlan(plan);

  const planEnd = Math.max(
    0,
    ...((plan || []).map((operation) => operation.end_time)),
  );
  updateHorizon(planEnd);
  refreshBarStates(app.currentTime);
}

function updateHorizon(nextHorizon) {
  if (nextHorizon <= app.horizon) {
    return;
  }
  app.horizon = Math.max(100, Math.ceil(nextHorizon));
  updateVisibleSpan();
  for (const bar of app.bars.values()) {
    positionBar(bar);
  }
  renderAxis();
  renderPlayhead();
}

function updateVisibleSpan() {
  const baseSpan = Math.max(
    60,
    Math.min(150, Math.ceil(app.horizon / 6)),
  );
  app.visibleSpan = baseSpan / (app.displayPercent / 100);
}

function syncDisplaySelect(percent) {
  const value = String(Math.round(percent));
  if (![...elements.displaySelect.options].some((option) => option.value === value)) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = `${value}%`;
    elements.displaySelect.append(option);
  }
  elements.displaySelect.value = value;
}

function applyDisplayPercent(percent) {
  app.displayPercent = Math.max(25, Math.min(300, Number(percent)));
  syncDisplaySelect(app.displayPercent);
  const scale = app.displayPercent / 100;
  const root = document.documentElement;
  root.style.setProperty("--board-scale", String(scale));
  root.style.setProperty("--lane-height", `${72 * scale}px`);
  root.style.setProperty("--bar-top", `${9 * scale}px`);
  root.style.setProperty("--bar-height", `${54 * scale}px`);
  root.style.setProperty("--bar-line-height", `${52 * scale}px`);
  root.style.setProperty(
    "--bar-font-size",
    `${Math.max(8, 11 * scale)  * CHART_FONT_SCALE}px`,
  );
  root.style.setProperty(
    "--machine-font-size",
    `${Math.max(8, 11 * scale)  * CHART_FONT_SCALE}px`,
  );
  root.style.setProperty(
    "--pending-font-size",
    `${Math.max(8, 10 * scale)  * CHART_FONT_SCALE}px`,
  );
  root.style.setProperty(
    "--pending-chip-width",
    `${78 * scale}px`,
  );
  root.style.setProperty(
    "--pending-chip-height",
    `${40 * scale}px`,
  );
  updateVisibleSpan();
  refreshBarStates(app.currentTime);
  renderAxis();
  if (!elements.machineBoardView.classList.contains("hidden")) {
    window.requestAnimationFrame(() => {
      renderMachineDetectionCharts();
      resizeMachineCharts();
    });
  } else if (
    !elements.materialBoardView.classList.contains("hidden")
  ) {
    renderMaterialInventoryBoard();
  }
  window.KGPanel?.onProcessChanged?.(app.activeProcessId);
}

function syncAutoJobSubmission(config = {}) {
  elements.autoJobSubmit.checked = Boolean(config.enabled);
}

function syncAutoMachineAnomaly(config = {}) {
  elements.autoMachineAnomaly.checked = Boolean(config.enabled);
}

function syncAnomalyHandling(config = {}) {
  app.anomalyHandlingEnabled = Boolean(config.enabled);
  elements.autoMachineAnomaly.disabled = !app.anomalyHandlingEnabled;
  elements.insertAnomalyButton.disabled =
    !app.anomalyHandlingEnabled || app.status !== "running";
  elements.autoMachineAnomaly.closest("label").title =
    app.anomalyHandlingEnabled
      ? "设备异常处置已启用"
      : "设备异常处置已关闭：仅执行调度计算";
}

function renderAxis() {
  while (elements.timeAxis.children.length < 5) {
    const label = document.createElement("span");
    label.className = "axis-label";
    elements.timeAxis.append(label);
  }
  for (let index = 0; index <= 4; index += 1) {
    const label = elements.timeAxis.children[index];
    label.className = `axis-label${index === 2 ? " current" : ""}`;
    label.style.left = `${index * 25}%`;
    const offset = ((index / 4) - 0.5) * app.visibleSpan;
    const timestamp = Math.round(app.currentTime + offset);
    label.textContent = index === 2 ? `T+${timestamp}` : `${timestamp}`;
  }
}

function renderPlayhead() {
  elements.playhead.style.left = "var(--playhead-position, 50%)";
}

function refreshBarStates(currentTime) {
  for (const [key, bar] of app.bars.entries()) {
    const start = Number(bar.dataset.start);
    const end = Number(bar.dataset.end);
    let stateClass = "";
    if (end <= currentTime) {
      stateClass = "completed";
    } else if (start <= currentTime) {
      stateClass = "running";
    }
    if (stateClass === "completed" && bar.classList.contains("running")) {
      bar.classList.remove("running");
    } else if (stateClass === "running" && bar.classList.contains("completed")) {
      bar.classList.remove("completed");
    } else if (stateClass === "" ) {
      bar.classList.remove("running", "completed");
    }
    if (stateClass && !bar.classList.contains(stateClass)) {
      bar.classList.add(stateClass);
    }
    positionBar(bar);
  }
  refreshTransportSegments(currentTime);
  refreshMaterialAnomalyLanes(currentTime);
}

function updateMachineStates(states) {
  const orderedStates = [...(states || [])].sort(
    (left, right) => left.id - right.id,
  );
  app.machineStates = orderedStates;
  for (const state of orderedStates) {
    const lane = ensureLane(state.id);
    const statusText =
      state.status === "busy"
        ? "加工"
        : state.status === "scheduled"
          ? "排队"
          : state.status === "failed"
            ? "故障"
            : state.status === "repairing"
              ? "维修"
              : state.status === "degraded"
                ? "降效"
          : "空闲";
    lane.lane.dataset.machineStatus = state.status;
    lane.status.textContent = `${statusText} · ${state.pending}`;
    const anomalyLabel =
      MACHINE_ANOMALY_BADGE_TEXT[state.anomaly_type]
      || (state.status === "failed"
        ? "设备故障"
        : state.status === "repairing"
          ? "维修中"
          : state.status === "degraded"
            ? "降额"
            : "");
    const hasMachineAnomaly = Boolean(anomalyLabel);
    lane.lane.classList.toggle(
      "has-active-machine-anomaly",
      hasMachineAnomaly,
    );
    lane.machineAlert.hidden = !hasMachineAnomaly;
    if (hasMachineAnomaly) {
      lane.machineAlert.textContent = anomalyLabel;
      const recoveryText = state.recovery_time === null
        || state.recovery_time === undefined
        ? "等待恢复"
        : `预计 T+${formatTime(state.recovery_time)} 恢复`;
      lane.machineAlert.title =
        `设备异常 / ${anomalyLabel} / ${recoveryText}`;
    } else {
      lane.machineAlert.removeAttribute("title");
    }
  }
  if (elements.anomalyDialog.open) {
    syncAnomalyMachineAvailability();
  }
  refreshProcessTabAlerts();
}

function formatMaterialQuantity(value) {
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue)) {
    return "--";
  }
  return numericValue.toLocaleString("zh-CN", {
    maximumFractionDigits: 2,
  });
}

function materialDisplayInfo(materialId) {
  const catalog = app.materialCatalog[materialId] || {};
  const unitText = {
    piece: "件",
    set: "套",
  }[catalog.unit] || catalog.unit || "";
  return {
    name: catalog.material_name || "未命名物料",
    unit: unitText,
  };
}

function createMaterialInventoryCard(machine) {
  const card = document.createElement("article");
  card.className = "material-card";
  card.dataset.machineId = machine.id;

  const heading = document.createElement("div");
  heading.className = "material-card-heading";
  const titleGroup = document.createElement("div");
  const title = document.createElement("h3");
  title.textContent =
    `M${String(machine.local_id || machine.id + 1).padStart(2, "0")}`;
  const subtitle = document.createElement("span");
  subtitle.textContent = `全局机器 ${machine.id}`;
  titleGroup.append(title, subtitle);
  const count = document.createElement("span");
  count.className = "material-kind-count";
  const materials = Object.entries(machine.materials || {});
  count.textContent = `${materials.length} 种`;
  heading.append(titleGroup, count);

  const list = document.createElement("div");
  list.className = "material-stock-list";
  if (materials.length === 0) {
    const empty = document.createElement("div");
    empty.className = "material-stock-empty";
    empty.textContent = "暂无物料库存数据";
    list.append(empty);
  } else {
    materials.sort(([left], [right]) => left.localeCompare(right));
    for (const [materialId, quantity] of materials) {
      const info = materialDisplayInfo(materialId);
      const row = document.createElement("div");
      row.className = "material-stock-row";
      const label = document.createElement("div");
      label.className = "material-stock-label";
      const name = document.createElement("strong");
      name.textContent = info.name;
      label.append(name);
      const amount = document.createElement("div");
      amount.className = "material-stock-amount";
      amount.textContent = formatMaterialQuantity(quantity);
      const unit = document.createElement("small");
      unit.textContent = info.unit;
      amount.append(unit);
      row.append(label, amount);
      list.append(row);
    }
  }
  card.append(heading, list);
  return card;
}

function renderMaterialInventoryBoard() {
  const processId = String(app.activeProcessId);
  const machineStates = app.processMachineStates.get(processId)
    || app.latestSnapshot?.machine_states
    || [];
  if (machineStates.length === 0) {
    elements.materialBoardSummary.textContent = "等待运行开始";
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "开始运行后显示当前工艺机器物料库存";
    elements.materialBoardGrid.replaceChildren(empty);
    return;
  }

  const orderedMachines = [...machineStates].sort(
    (left, right) => (
      Number(left.local_id || left.id)
      - Number(right.local_id || right.id)
    ),
  );
  const materialTypes = new Set();
  for (const machine of orderedMachines) {
    for (const materialId of Object.keys(machine.materials || {})) {
      materialTypes.add(materialId);
    }
  }
  elements.materialBoardSummary.textContent =
    `${currentProcessDefinition().name || "当前工艺"} · `
    + `${orderedMachines.length} 台设备 · ${materialTypes.size} 种物料`;
  const fragment = document.createDocumentFragment();
  for (const machine of orderedMachines) {
    fragment.append(createMaterialInventoryCard(machine));
  }
  elements.materialBoardGrid.replaceChildren(fragment);
}

const MACHINE_STATUS_TEXT = {
  idle: "空闲",
  busy: "加工中",
  scheduled: "排队中",
  failed: "故障",
  repairing: "维修中",
  degraded: "降效运行",
};

function createMachineCard(detection) {
  const card = document.createElement("article");
  card.className = "machine-card";

  const heading = document.createElement("div");
  heading.className = "machine-card-heading";
  const title = document.createElement("h3");
  title.textContent =
    `${currentProcessDefinition().name || "当前工艺"} · `
    + `检测设备 ${formatMachineDisplayId(
      Number(detection.machine_id) + 1,
    )}`;
  const severityBadge = document.createElement("span");
  severityBadge.className = "machine-severity-badge hidden";
  heading.append(title, severityBadge);

  const source = document.createElement("div");
  source.className = "machine-card-source";
  const currentValues = document.createElement("div");
  currentValues.className = "machine-card-current-values";
  const chartNote = document.createElement("div");
  chartNote.className = "machine-chart-note";
  chartNote.textContent = "折线为归一化趋势 · 橙色背景为预警区 · 红色背景为故障区";
  const chartElement = document.createElement("div");
  chartElement.className = "machine-detection-chart";

  card.append(
    heading,
    source,
    currentValues,
    chartNote,
    chartElement,
  );
  const entry = {
    card,
    source,
    currentValues,
    chartNote,
    severityBadge,
    chartElement,
    chart: null,
    detection: null,
  };
  app.machineCards.set(detection.machine_id, entry);
  return entry;
}

function renderMachineDetectionBoard(detections, error = null) {
  if (detections.length === 0) {
    elements.machineBoardSummary.textContent =
      error ? "检测接口不可用" : "暂无设备数据";
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = error || "等待检测数据";
    elements.machineCardGrid.replaceChildren(empty);
    return;
  }

  elements.machineBoardSummary.textContent =
    `${currentProcessDefinition().name || "当前工艺"} · `
    + `检测设备 ${detections.length} 台 · `
    + `最近 ${detections[0]?.history_points || 0} 个时间点`;

  const fragment = document.createDocumentFragment();
  for (const detection of detections) {
    let entry = app.machineCards.get(detection.machine_id);
    if (!entry) {
      entry = createMachineCard(detection);
    }
    fragment.append(entry.card);
  }
  elements.machineCardGrid.replaceChildren(fragment);
  renderMachineDetectionCharts();
}

function buildDetectionWindows() {
  const detections = [];
  for (const machine of app.detectionMachines) {
    const machineId = Number(machine.machine_id);
    const buffer = app.detectionBuffers.get(machineId) || [];
    if (buffer.length === 0) {
      continue;
    }
    const values = {};
    for (const field of app.detectionFields) {
      values[field.name] = buffer.map(
        (frame) => Number(frame.values?.[field.name] || 0),
      );
    }
    detections.push({
      machine_id: machineId,
      prediction: app.detectionPredictions.get(machineId) || null,
      T: Number(buffer.at(-1)?.T || machine.T || 0),
      history_points: buffer.length,
      prediction_horizon: app.detectionPredictionHorizon,
      fields: app.detectionFields,
      timestamps: buffer.map((frame) => Number(frame.t_effective || 0)),
      values,
      label: buffer.map((frame) => Number(frame.label || 0)),
      warn: buffer.map((frame) => Number(frame.warn || 0)),
      wrapped: buffer.map((frame, index) => (
        index > 0
        && Number(frame.t) > Number(buffer[index - 1].t)
        && Number(frame.t_effective)
          < Number(buffer[index - 1].t_effective)
      )),
      source: "overview",
    });
  }
  return detections.sort(
    (left, right) => Number(left.machine_id) - Number(right.machine_id),
  );
}

function renderDetectionBuffers(error = null) {
  const detections = buildDetectionWindows();
  app.machineDetection.clear();
  for (const detection of detections) {
    app.machineDetection.set(detection.machine_id, detection);
  }
  if (error && detections.length > 0) {
    elements.machineBoardSummary.textContent =
      `数据更新失败，继续显示最近数据：${error}`;
    renderMachineDetectionBoard(detections, null);
    return;
  }
  renderMachineDetectionBoard(detections, error);
}

async function pollDetectionPrediction(timestamp) {
  try {
    const response = await fetch(
      `/api/detection/predict?t=${timestamp}`
      + `&machine_count=${app.detectionMachineCount}`
      + `&process_id=${app.detectionProcessId || 1}`,
      { cache: "no-store" },
    );
    const payload = await response.json();
    if (!response.ok || payload.success === false) {
      throw new Error(payload.error || `HTTP ${response.status}`);
    }
    if (Number(payload.t) !== Number(timestamp)) {
      throw new Error("预测响应时间点与 overview 请求不一致");
    }
    for (const prediction of payload.predictions || []) {
      app.detectionPredictions.set(
        Number(prediction.machine_id),
        prediction,
      );
    }
    if (Array.isArray(payload.injected_events) && payload.injected_events.length > 0) {
      window.KGPanel?.ingestInjectedEvents?.(payload.injected_events);
    }
    app.detectionPredictionError = null;
    renderDetectionBuffers();
  } catch (error) {
    app.detectionPredictionError = error.message;
  }
}

function maybeRequestDetectionPrediction(timestamp) {
  const numericTimestamp = Number(timestamp);
  const interval = Math.max(
    1,
    Number(app.detectionPredictionInterval || 5),
  );
  if (
    !Number.isInteger(numericTimestamp)
    || numericTimestamp % interval !== 0
    || (
      app.detectionLastPredictionT !== null
      && numericTimestamp <= app.detectionLastPredictionT
    )
  ) {
    return;
  }
  app.detectionLastPredictionT = numericTimestamp;
  void pollDetectionPrediction(numericTimestamp);
}

async function pollDetectionOverview() {
  if (app.detectionLoading) {
    return;
  }
  app.detectionLoading = true;
  try {
    const batchSize = Math.max(1, Math.round(Number(app.speed || 1)));
    const requests = Array.from({ length: batchSize }, (_, offset) => {
      const timestamp = app.detectionT + offset;
      return fetch(
        `/api/detection/overview?t=${timestamp}`
        + `&machine_count=${app.detectionMachineCount}`
        + `&process_id=${app.detectionProcessId || 1}`,
        { cache: "no-store" },
      ).then(async (response) => {
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.error || `HTTP ${response.status}`);
        }
        return payload;
      });
    });
    const settled = await Promise.allSettled(requests);
    const payloads = settled
      .filter((result) => result.status === "fulfilled")
      .map((result) => result.value)
      .sort((left, right) => Number(left.t) - Number(right.t));
    if (payloads.length === 0) {
      const firstError = settled.find(
        (result) => result.status === "rejected",
      );
      throw firstError?.reason || new Error("overview 请求失败");
    }
    if (app.status !== "running") {
      return;
    }
    for (const payload of payloads) {
      const machines = payload.machines || [];
      app.detectionMachines = machines.map((machine) => ({
        machine_id: Number(machine.machine_id),
        T: Number(machine.T || 0),
      }));
      for (const machine of machines) {
        const machineId = Number(machine.machine_id);
        const buffer = app.detectionBuffers.get(machineId) || [];
        buffer.push({
          t: Number(payload.t),
          t_effective: Number(machine.t_effective),
          T: Number(machine.T),
          values: machine.values || {},
          label: Number(machine.label || 0),
          warn: Number(machine.warn || 0),
        });
        if (buffer.length > app.detectionHistoryPoints) {
          buffer.splice(0, buffer.length - app.detectionHistoryPoints);
        }
        app.detectionBuffers.set(machineId, buffer);
      }
      app.detectionPredictionHorizon = Number(
        payload.prediction_horizon || 20,
      );
      maybeRequestDetectionPrediction(payload.t);
    }
    app.detectionT += batchSize;
    app.detectionError = null;
    renderDetectionBuffers();
  } catch (error) {
    app.detectionError = error.message;
    renderDetectionBuffers(app.detectionError);
  } finally {
    app.detectionLoading = false;
  }
}

async function initializeMachineDetection(
  machineCount,
  processId = app.activeProcessId,
  initialT = 0,
) {
  if (app.detectionInitializing) {
    return;
  }
  app.detectionInitializing = true;
  pauseDetectionPolling();
  try {
    const count = Math.max(1, Number(machineCount || 1));
    const metaResponse = await fetch(
      `/api/detection/meta?process_id=${Number(processId)}`,
      { cache: "no-store" },
    );
    const meta = await metaResponse.json();
    if (!metaResponse.ok) {
      throw new Error(meta.error || `HTTP ${metaResponse.status}`);
    }
    app.detectionFields = meta.selected_features || [];
    app.detectionProtocol = String(meta.protocol || "legacy");
    app.detectionHistoryPoints = Number(meta.history_points || 60);
    app.detectionPollInterval = Number(meta.poll_interval_ms || 1000);
    app.detectionPredictionInterval = Number(
      meta.prediction_interval || 5,
    );
    app.detectionMachineCount = count;
    app.detectionProcessId = Number(processId);
    app.detectionInitialT = Number(initialT || 0);
    app.detectionStreamGeneration = app.generation;
    app.detectionMachines = [];
    app.detectionT = app.detectionInitialT;
    app.detectionLastPredictionT = null;
    app.detectionPredictionError = null;
    app.detectionBuffers.clear();
    app.detectionPredictions.clear();
    for (const entry of app.machineCards.values()) {
      entry.chart?.dispose();
    }
    app.machineCards.clear();
    app.machineDetection.clear();
    renderDetectionBuffers();
    await pollDetectionOverview();
    if (app.detectionTimer !== null) {
      window.clearInterval(app.detectionTimer);
    }
    if (app.status === "running") {
      resumeDetectionPolling();
    }
  } catch (error) {
    app.detectionError = error.message;
    renderDetectionBuffers(app.detectionError);
  } finally {
    app.detectionInitializing = false;
  }
}

function pauseDetectionPolling() {
  if (app.detectionTimer !== null) {
    window.clearInterval(app.detectionTimer);
    app.detectionTimer = null;
  }
}

function clearDetectionStream() {
  pauseDetectionPolling();
  app.detectionStreamGeneration = null;
  app.detectionMachineCount = null;
  app.detectionProcessId = null;
  app.detectionInitialT = 0;
  app.detectionProcessId = null;
  app.detectionInitialT = 0;
  app.detectionMachines = [];
  app.detectionLastPredictionT = null;
  app.detectionPredictionError = null;
  app.detectionUnavailableProcessId = null;
  app.detectionBuffers.clear();
  app.detectionPredictions.clear();
  for (const entry of app.machineCards.values()) {
    entry.chart?.dispose();
  }
  app.machineCards.clear();
  app.machineDetection.clear();
  renderDetectionBuffers();
}

function renderDetectionUnavailable(processId) {
  clearDetectionStream();
  app.detectionUnavailableProcessId = Number(processId);
  elements.machineBoardSummary.textContent =
    "当前工艺暂未接入设备检测数据";
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = "该工艺检测数据源尚未配置";
  elements.machineCardGrid.replaceChildren(empty);
}

function resumeDetectionPolling(immediate = false) {
  pauseDetectionPolling();
  if (immediate) {
    void pollDetectionOverview();
  }
  app.detectionTimer = window.setInterval(
    pollDetectionOverview,
    app.detectionPollInterval,
  );
}

function syncDetectionWithSimulation(status) {
  if (status !== "running") {
    pauseDetectionPolling();
    return;
  }
  if (app.generation === null || app.processCatalog.length === 0) {
    return;
  }
  const process = currentProcessDefinition();
  const machineCount = Number(process.machine_count || 1);
  const processId = Number(process.id);
  if (process.detection_available === false) {
    if (app.detectionUnavailableProcessId !== processId) {
      renderDetectionUnavailable(processId);
    }
    return;
  }
  app.detectionUnavailableProcessId = null;
  if (
    app.detectionStreamGeneration !== app.generation
    || app.detectionMachineCount !== machineCount
    || app.detectionProcessId !== processId
  ) {
    void initializeMachineDetection(
      machineCount,
      processId,
      process.detection_start_t,
    );
    return;
  }
  if (app.detectionTimer === null && !app.detectionInitializing) {
    resumeDetectionPolling(true);
  }
}

function flagRanges(flags, timestamps) {
  const ranges = [];
  let start = null;
  for (let index = 0; index <= flags.length; index += 1) {
    const active = index < flags.length && flags[index];
    if (active && start === null) {
      start = index;
    } else if (!active && start !== null) {
      ranges.push([
        { xAxis: timestamps[start] },
        { xAxis: timestamps[index - 1] },
      ]);
      start = null;
    }
  }
  return ranges;
}

const DETECTION_COLORS = {
  TP2: "#35d6c8",
  TP3: "#6fa8ff",
  H1: "#9b8cff",
  DV_pressure: "#f08ac9",
  Reservoirs: "#c6d95b",
  Oil_temperature: "#ffbd59",
  Motor_current: "#4a9fff",
};

function normalizedSeries(values, field) {
  const minimum = Number(field.min ?? field.agg_min);
  const maximum = Number(field.max ?? field.agg_max);
  if (!Number.isFinite(minimum) || maximum === minimum) {
    return values.map(() => 50);
  }
  return values.map((value) => ((value - minimum) / (maximum - minimum)) * 100);
}

function ensureMachineChart(entry) {
  if (entry.chart || !window.echarts) {
    return entry.chart;
  }
  entry.chart = window.echarts.init(entry.chartElement, null, {
    renderer: "canvas",
  });
  return entry.chart;
}

function renderMachineDetectionCharts() {
  const boardVisible = !elements.machineBoardView.classList.contains("hidden");
  const scale = app.displayPercent / 100;
  for (const [machineId, entry] of app.machineCards.entries()) {
    const detection = app.machineDetection.get(machineId);
    if (!detection) {
      continue;
    }
    entry.detection = detection;
    const prediction = detection.prediction;
    const hasPrediction = prediction && !prediction.error;
    entry.severityBadge.classList.toggle("hidden", !hasPrediction);
    if (hasPrediction) {
      const severityLevel = prediction.severity_level || (
        prediction.is_alarm ? "异常" : "L0"
      );
      const severityName = prediction.severity_name || (
        prediction.is_alarm ? "异常" : "正常"
      );
      entry.severityBadge.textContent =
        `${severityLevel} · ${severityName}`;
      entry.severityBadge.dataset.severity = severityLevel;
      entry.severityBadge.title =
        `异常类型：${prediction.anomaly_type || "normal"}\n`
        + `异常得分：${Number(
          prediction.anomaly_score ?? prediction.probability ?? 0
        ).toFixed(4)}`;
    }
    entry.chartNote.textContent = app.detectionProtocol === "mfddt"
      ? "折线为电机 8 通道趋势 · 等级来自实时检测模型"
      : "折线为归一化趋势 · 橙色背景为预警区 · 红色背景为故障区";
    const firstTimestamp = detection.timestamps?.[0] ?? "--";
    const lastTimestamp = detection.timestamps?.at(-1) ?? "--";
    const sourceText =
      `流式接口 · T${firstTimestamp}—T${lastTimestamp} · `
      + `${detection.history_points} 个时间点`;
    entry.source.textContent = sourceText;
    entry.source.title = sourceText;
    const continuousFields = (detection.fields || []).filter(
      (field) => field.type === "continuous",
    );
    const currentValue = (field) => (
      detection.values[field.name]?.at(-1) ?? 0
    );
    entry.currentValues.replaceChildren(
      ...continuousFields.map((field) => {
        const item = document.createElement("span");
        const label = document.createElement("span");
        label.textContent = field.label;
        const value = document.createElement("strong");
        value.textContent =
          `${Number(currentValue(field)).toFixed(3)}${field.unit}`;
        item.append(label, value);
        return item;
      }),
    );
    if (!boardVisible) {
      continue;
    }
    const chart = ensureMachineChart(entry);
    if (!chart) {
      entry.chartElement.textContent = "ECharts 未加载";
      continue;
    }
    const slotCount = app.detectionHistoryPoints;
    const slotLabels = Array.from(
      { length: slotCount },
      (_, index) => String(index),
    );
    const padding = Math.max(
      0,
      slotCount - detection.history_points,
    );
    const visibleSlotLabels = slotLabels.slice(padding);
    const warnAreas = flagRanges(
      detection.warn || [],
      visibleSlotLabels,
    ).map((range) => [
      {
        xAxis: range[0].xAxis,
        itemStyle: { color: "rgba(230, 159, 0, 0.1)" },
      },
      { xAxis: range[1].xAxis },
    ]);
    const faultAreas = flagRanges(
      detection.label || [],
      visibleSlotLabels,
    ).map((range) => [
      {
        xAxis: range[0].xAxis,
        itemStyle: { color: "rgba(213, 94, 0, 0.2)" },
      },
      { xAxis: range[1].xAxis },
    ]);
    const series = continuousFields.map((field, index) => {
      const normalized = normalizedSeries(
        detection.values[field.name] || [],
        field,
      );
      for (let pointIndex = 0; pointIndex < normalized.length; pointIndex += 1) {
        if (detection.wrapped?.[pointIndex]) {
          normalized[pointIndex] = null;
        }
      }
      const shifted = [
        ...Array(padding).fill(null),
        ...normalized,
      ];
      return {
        name: field.label,
        type: "line",
        data: shifted,
        showSymbol: false,
        smooth: 0.18,
        lineStyle: {
          width: (index === 0 ? 1.8 : 1.4) * scale,
          color: DETECTION_COLORS[field.name] || "#8ecbd8",
        },
        emphasis: { focus: "series" },
        markArea: index === 0
          ? {
            silent: true,
            data: [...warnAreas, ...faultAreas],
          }
          : undefined,
      };
    });
    chart.setOption({
      animationDuration: 0,
      animationDurationUpdate: 320,
      animationEasingUpdate: "linear",
      animationThreshold: 5000,
      backgroundColor: "transparent",
      color: Object.values(DETECTION_COLORS),
      legend: {
        type: "scroll",
        orient: "horizontal",
        top: 2 * scale,
        left: 4 * scale,
        right: 4 * scale,
        itemGap: 8 * scale,
        itemWidth: 10 * scale,
        itemHeight: 5 * scale,
        pageIconSize: Math.max(7, 9 * scale),
        pageIconColor: "#8ecbd8",
        pageIconInactiveColor: "#415d68",
        pageTextStyle: {
          color: "#526d79",
          fontSize: Math.max(7, 9 * scale) * CHART_FONT_SCALE,
        },
        textStyle: {
          color: "#526d79",
          fontSize: Math.max(7, 9 * scale) * CHART_FONT_SCALE,
          width: 72 * scale,
          overflow: "truncate",
        },
      },
      grid: {
        top: 38 * scale,
        right: 8 * scale,
        bottom: 18 * scale,
        left: 8 * scale,
      },
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(7, 18, 28, 0.96)",
        borderColor: "rgba(120, 178, 194, 0.28)",
        textStyle: {
          color: "#e9f4f7",
          fontSize: Math.max(7, 10 * scale) * CHART_FONT_SCALE,
        },
        formatter: (params) => {
          if (!params.length) {
            return "";
          }
          const index = params[0].dataIndex - padding;
          if (index < 0 || index >= detection.timestamps.length) {
            return "";
          }
          const lines = [`T${detection.timestamps[index]}`];
          for (const field of detection.fields) {
            const value = detection.values[field.name][index];
            lines.push(
              `${field.label}: ${Number(value).toFixed(4)}${field.unit}`,
            );
          }
          if (app.detectionProtocol === "mfddt") {
            const currentPrediction = detection.prediction;
            if (currentPrediction) {
              lines.push(
                `模型等级: ${currentPrediction.severity_level || "-"} `
                + `${currentPrediction.severity_name || ""}`,
                `异常类型: ${currentPrediction.anomaly_type || "-"}`,
              );
            }
          } else {
            lines.push(
              `故障标签: ${detection.label[index]}`,
              `预警区: ${detection.warn[index]}`,
            );
          }
          return lines.join("<br>");
        },
      },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: slotLabels,
        axisLine: { lineStyle: { color: "rgba(120, 178, 194, 0.22)" } },
        axisTick: { show: false },
        axisLabel: {
          color: "#718f9b",
          fontSize: Math.max(7, 8 * scale) * CHART_FONT_SCALE,
          interval: 19,
          formatter: (value) => `T${Number(value) - slotCount + 1}`,
        },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        show: false,
      },
      series,
    }, { notMerge: false, lazyUpdate: false });
  }
}

function resizeMachineCharts() {
  for (const entry of app.machineCards.values()) {
    entry.chart?.resize();
  }
}

function orderStatusDetail(order) {
  const counts = order.status_counts || {};
  return [
    `加工中 ${Number(counts.processing || 0)}`,
    `已完成 ${Number(counts.completed || 0)}`,
    `已取消 ${Number(counts.canceled || 0)}`,
  ].join(" · ");
}

function createOrderCard(order) {
  const details = document.createElement("details");
  details.className = "order-card";
  details.open = false;

  const summary = document.createElement("summary");
  summary.className = "order-card-summary";
  const identity = document.createElement("strong");
  identity.className = "order-identity";
  identity.textContent = order.order_id;
  const source = document.createElement("span");
  source.className = "order-source";
  source.textContent =
    ORDER_SOURCE_TEXT[order.source] || order.source || "订单";
  const status = document.createElement("span");
  status.className = `order-status ${order.status || "processing"}`;
  status.textContent =
    ORDER_STATUS_TEXT[order.status] || order.status || "进行中";
  summary.append(identity, source, status);

  const body = document.createElement("div");
  body.className = "order-card-body";
  const summaryText = document.createElement("div");
  summaryText.className = "order-job-summary";
  summaryText.textContent =
    `${order.job_count || 0} 个作业 · ${orderStatusDetail(order)}`;
  body.append(summaryText);
  for (const jobId of order.job_ids || []) {
    const chip = document.createElement("span");
    chip.className = "order-job-chip";
    chip.textContent = `J${String(jobId).padStart(3, "0")}`;
    body.append(chip);
  }
  details.append(summary, body);
  return details;
}

function renderOrderBatches(orders) {
  const ordered = [...(orders || [])].sort(
    (left, right) => (
      Number(left.submitted_at) - Number(right.submitted_at)
      || String(left.order_id).localeCompare(String(right.order_id))
    ),
  );
  app.orderBatches = ordered;
  elements.orderCount.textContent = `${ordered.length} 单`;
  const signature = JSON.stringify(ordered);
  if (signature === app.orderListSignature) {
    return;
  }
  app.orderListSignature = signature;
  elements.orderList.replaceChildren();
  if (ordered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "等待订单";
    elements.orderList.append(empty);
    return;
  }
  for (const order of ordered) {
    elements.orderList.append(createOrderCard(order));
  }
}

function jobStatusLabel(job) {
  if (job.status === "processing") {
    return PROCESS_ACTIVE_STATUS_TEXT[Number(job.current_stage)]
      || JOB_STATUS_TEXT.processing;
  }
  return JOB_STATUS_TEXT[job.status] || job.status;
}

function jobGroupKey(job) {
  if (job.status !== "processing") {
    return job.status;
  }
  const stage = Number(job.current_stage);
  return PROCESS_ACTIVE_STATUS_TEXT[stage]
    ? `stage-${stage}`
    : "stage-1";
}

function createJobRow(job) {
  const row = document.createElement("div");
  row.className = `job-row job-${job.status}`;
  row.dataset.jobId = String(job.job_id);
  row.tabIndex = 0;
  row.setAttribute("role", "button");
  row.setAttribute(
    "aria-pressed",
    String(Number(app.selectedJobId) === Number(job.job_id)),
  );
  row.setAttribute(
    "aria-label",
    `查看作业 J${String(job.job_id).padStart(3, "0")} 详情`,
  );
  row.classList.toggle(
    "selected",
    Number(app.selectedJobId) === Number(job.job_id),
  );

  const identity = document.createElement("span");
  identity.className = "job-id";
  identity.textContent = `J${String(job.job_id).padStart(3, "0")}`;

  const badge = document.createElement("span");
  badge.className = `job-status-badge ${job.status}`;
  badge.textContent = jobStatusLabel(job);

  const detail = document.createElement("span");
  detail.className = "job-detail";
  const progress =
    `${job.completed_operations}/${job.operation_count} 道`;
  if (job.status === "canceled") {
    const canceledAt = job.canceled_at === null
      ? ""
      : ` · T+${formatTime(job.canceled_at)}`;
    detail.textContent = `${progress}${canceledAt}`;
  } else if (job.status === "completed") {
    const completionTime = job.completion_time === null
      ? ""
      : ` · T+${formatTime(job.completion_time)}`;
    detail.textContent = `${progress}${completionTime}`;
  } else if ((job.current_operations || []).length > 0) {
    const current = job.current_operations[0];
    detail.textContent =
      `O${operationDisplayIndex(current)} · M${current.machine_id} · ${progress}`;
  } else {
    detail.textContent = `等待加工 · ${progress}`;
  }
  row.append(identity, badge, detail);
  return row;
}

function ensureJobGroup(group) {
  if (app.jobGroups.has(group.key)) {
    return app.jobGroups.get(group.key);
  }

  const details = document.createElement("details");
  details.className = `job-group job-group-${group.className}`;
  details.dataset.jobStage = group.stage || group.key;
  details.open =
    app.jobGroupOpen[group.key]
    ?? DEFAULT_JOB_GROUP_OPEN[group.key];

  const summary = document.createElement("summary");
  summary.className = "job-group-summary";
  const label = document.createElement("span");
  label.className = "job-group-label";
  label.textContent = group.label;
  const count = document.createElement("span");
  count.className = "job-group-count";
  count.textContent = "0";
  summary.append(label, count);
  summary.addEventListener("click", () => {
    app.jobGroupOpen[group.key] = !details.open;
  });

  const body = document.createElement("div");
  body.className = "job-group-body";
  details.append(summary, body);
  details.addEventListener("toggle", () => {
    if (details.isConnected) {
      app.jobGroupOpen[group.key] = details.open;
      if (details.open) {
        app.jobListRefreshPaused = true;
      } else if (!hasOpenJobGroup()) {
        app.jobListRefreshPaused = false;
        window.requestAnimationFrame(() => {
          renderJobStates(app.jobStates);
        });
      }
    }
  });
  elements.jobList.append(details);

  const entry = {
    details,
    count,
    body,
    signature: null,
  };
  app.jobGroups.set(group.key, entry);
  return entry;
}

function hasOpenJobGroup() {
  return [...app.jobGroups.values()].some(
    (entry) => entry.details.open,
  );
}

function renderJobStates(states) {
  const orderedStates = [...(states || [])].sort(
    (left, right) => left.job_id - right.job_id,
  );
  app.jobStates = orderedStates;
  if (app.jobListRefreshPaused) {
    refreshSelectedJobDetail();
    return;
  }
  elements.jobCount.textContent = String(orderedStates.length);
  elements.jobList.querySelector(".empty-state")?.remove();

  for (const group of JOB_GROUPS) {
    const groupJobs = orderedStates.filter(
      (job) => jobGroupKey(job) === group.key,
    );
    const entry = ensureJobGroup(group);
    entry.count.textContent = String(groupJobs.length);
    const signature = JSON.stringify(
      groupJobs.map((job) => [
        job.job_id,
        job.status,
        job.current_stage,
        job.operation_count,
        job.completed_operations,
        job.current_operations,
        job.canceled_at,
        job.completion_time,
      ]),
    );
    if (entry.signature === signature) {
      continue;
    }

    entry.body.replaceChildren();
    if (groupJobs.length === 0) {
      const empty = document.createElement("span");
      empty.className = "job-group-empty";
      empty.textContent = "暂无作业";
      entry.body.append(empty);
    } else {
      for (const job of groupJobs) {
        entry.body.append(createJobRow(job));
      }
    }
    entry.signature = signature;
  }
  const selectedJob = orderedStates.find(
    (job) => Number(job.job_id) === Number(app.selectedJobId),
  );
  if (app.selectedJobId !== null && selectedJob === undefined) {
    app.selectedJobId = null;
    app.jobDetail = null;
    resetJobDetailPanel();
  }
  refreshSelectedJobDetail();
}

function resetJobDetailPanel() {
  setJobDetailExpanded(true);
  if (elements.jobDetailCaption) {
    elements.jobDetailCaption.textContent = "点击作业查看";
  }
  if (!elements.jobDetailBody) {
    return;
  }
  elements.jobDetailBody.replaceChildren();
  const empty = document.createElement("div");
  empty.className = "job-detail-empty";
  empty.textContent =
    "在作业明细中选择一个作业，这里将显示订单、进度、工序与设备信息。";
  elements.jobDetailBody.append(empty);
}

function setJobListExpanded(expanded) {
  elements.jobListPanel?.classList.toggle("collapsed", !expanded);
  elements.jobListToggle?.setAttribute("aria-expanded", String(expanded));
  syncJobPanelLayout();
}

function setJobDetailExpanded(expanded) {
  elements.jobDetailPanel?.classList.toggle("collapsed", !expanded);
  elements.jobDetailToggle?.setAttribute("aria-expanded", String(expanded));
  syncJobPanelLayout();
}

function setOrderListExpanded(expanded) {
  elements.orderListPanel?.classList.toggle("collapsed", !expanded);
  elements.orderListToggle?.setAttribute("aria-expanded", String(expanded));
  syncJobPanelLayout();
}

function syncJobPanelLayout() {
  const detailCollapsed =
    elements.jobDetailPanel?.classList.contains("collapsed");
  const jobListCollapsed =
    elements.jobListPanel?.classList.contains("collapsed");
  const fillOrders = (
    jobListCollapsed
    && detailCollapsed
  );
  elements.jobPanel?.classList.toggle("orders-fill", Boolean(fillOrders));
  elements.jobPanel?.classList.toggle(
    "job-list-fill",
    Boolean(detailCollapsed && !jobListCollapsed),
  );
  elements.jobPanel?.classList.toggle(
    "job-detail-fill",
    Boolean(!detailCollapsed && app.selectedJobId !== null),
  );
}

function setSelectedJobRow(jobId) {
  for (const row of elements.jobList.querySelectorAll(".job-row")) {
    const selected = Number(row.dataset.jobId) === Number(jobId);
    row.classList.toggle("selected", selected);
    row.setAttribute("aria-pressed", String(selected));
  }
}

function selectJob(jobId) {
  const normalizedId = Number(jobId);
  if (!Number.isInteger(normalizedId)) {
    return;
  }
  app.selectedJobId = normalizedId;
  app.jobDetail = null;
  app.jobDetailError = null;
  app.jobDetailLastFetchAt = 0;
  setOrderListExpanded(false);
  setJobDetailExpanded(true);
  setSelectedJobRow(normalizedId);
  renderJobDetailLoading(normalizedId);
  void loadJobDetail(normalizedId);
}

function refreshSelectedJobDetail() {
  if (
    app.selectedJobId === null
    || app.jobDetailLoading
    || app.status === "idle"
    || app.status === "preparing"
  ) {
    return;
  }
  if (
    performance.now() - app.jobDetailLastFetchAt
    < JOB_DETAIL_REFRESH_MS
  ) {
    return;
  }
  void loadJobDetail(app.selectedJobId);
}

async function loadJobDetail(jobId) {
  const normalizedId = Number(jobId);
  if (!Number.isInteger(normalizedId)) {
    return;
  }
  const requestSeq = app.jobDetailRequestSeq + 1;
  app.jobDetailRequestSeq = requestSeq;
  app.jobDetailLoading = true;
  app.jobDetailLastFetchAt = performance.now();
  try {
    const response = await fetch(
      `/api/jobs/${encodeURIComponent(normalizedId)}`,
      { cache: "no-store" },
    );
    const payload = await response.json();
    if (!response.ok || !payload.success) {
      throw new Error(payload.error || `HTTP ${response.status}`);
    }
    if (
      Number(app.selectedJobId) !== normalizedId
      || requestSeq !== app.jobDetailRequestSeq
    ) {
      return;
    }
    app.jobDetail = payload;
    app.jobDetailError = null;
    renderJobDetail(payload);
  } catch (error) {
    if (
      Number(app.selectedJobId) !== normalizedId
      || requestSeq !== app.jobDetailRequestSeq
    ) {
      return;
    }
    app.jobDetailError = error.message;
    renderJobDetailError(normalizedId, error.message);
  } finally {
    if (requestSeq === app.jobDetailRequestSeq) {
      app.jobDetailLoading = false;
    }
  }
}

function renderJobDetailLoading(jobId) {
  if (!elements.jobDetailBody || !elements.jobDetailCaption) {
    return;
  }
  const label = `J${String(jobId).padStart(3, "0")}`;
  elements.jobDetailCaption.textContent = `${label} · 读取中`;
  elements.jobDetailBody.replaceChildren();
  const loading = document.createElement("div");
  loading.className = "job-detail-empty";
  loading.textContent = `正在读取 ${label} 的作业信息...`;
  elements.jobDetailBody.append(loading);
}

function renderJobDetailError(jobId, message) {
  if (!elements.jobDetailBody || !elements.jobDetailCaption) {
    return;
  }
  const label = `J${String(jobId).padStart(3, "0")}`;
  elements.jobDetailCaption.textContent = `${label} · 读取失败`;
  elements.jobDetailBody.innerHTML = `
    <div class="job-detail-error">
      <strong>${escapeHtml(label)} 详情读取失败</strong>
      <span>${escapeHtml(message || "未知错误")}</span>
      <button type="button" class="secondary-button job-detail-retry">
        重新读取
      </button>
    </div>
  `;
  elements.jobDetailBody
    .querySelector(".job-detail-retry")
    ?.addEventListener("click", () => {
      app.jobDetailLastFetchAt = 0;
      renderJobDetailLoading(jobId);
      void loadJobDetail(jobId);
    });
}

function jobDetailTime(value) {
  if (value === null || value === undefined || value === "") {
    return "--";
  }
  return `T+${formatTime(value)}`;
}

function jobDetailNumber(value, digits = 1) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue)
    ? numericValue.toFixed(digits)
    : "--";
}

function jobOperationName(operation) {
  if (!operation) {
    return "--";
  }
  const stageOperation = operation.stage_operation_id;
  const index = Number.isFinite(Number(stageOperation))
    ? Number(stageOperation)
    : Number(operation.operation_id);
  return `O${index}`;
}

function jobMachineName(machineId) {
  return machineId === null || machineId === undefined
    ? "--"
    : `M${machineId}`;
}

function jobDetailEventDescription(event) {
  const parts = [];
  if (event.operation_id !== undefined && event.operation_id !== null) {
    parts.push(jobOperationName(event));
  }
  if (event.machine_id !== undefined && event.machine_id !== null) {
    parts.push(jobMachineName(event.machine_id));
  }
  if (event.anomaly_type) {
    parts.push(event.anomaly_type);
  }
  if (event.disposal_method) {
    parts.push(DISPOSAL_METHOD_TEXT[event.disposal_method] || event.disposal_method);
  }
  return parts.length > 0 ? parts.join(" · ") : event.type;
}

function renderJobDetail(payload) {
  if (!elements.jobDetailBody || !elements.jobDetailCaption) {
    return;
  }
  const job = payload.job || {};
  const order = payload.order;
  const currentOperation = payload.current_operation;
  const operations = payload.operations || [];
  const relatedMachines = payload.related_machines || [];
  const events = payload.events || [];
  const status = ["processing", "completed", "canceled"].includes(job.status)
    ? job.status
    : "processing";
  const statusText = JOB_STATUS_TEXT[job.status] || job.status || "未知";
  const label = `J${String(job.job_id).padStart(3, "0")}`;
  const progress = Math.max(
    0,
    Math.min(100, Number(job.progress_percent || 0)),
  );
  const stageLabel =
    job.current_stage_name
    || PROCESS_ACTIVE_STATUS_TEXT[Number(job.current_stage)]
    || `工艺 ${job.current_stage || "--"}`;
  const currentOperationText = currentOperation
    ? `${jobOperationName(currentOperation)} · ${JOB_OPERATION_STATUS_TEXT[currentOperation.status] || currentOperation.status || "待处理"}`
    : "全部工序已结束";
  const machineAlerts = relatedMachines.filter(
    (machine) => machine.anomaly_type,
  ).length;
  const materialEntries = Object.keys(job.material_consumption || {}).length;

  elements.jobDetailCaption.textContent =
    `${label} · ${statusText} · T+${formatTime(payload.current_time)}`;
  const operationRows = operations.map((operation) => {
    const operationStatus = Object.hasOwn(
      JOB_OPERATION_STATUS_TEXT,
      operation.status,
    )
      ? operation.status
      : "pending";
    const actualRange = (
      operation.actual_start === null
      || operation.actual_start === undefined
    )
      ? jobDetailTime(operation.planned_start)
      : `${jobDetailTime(operation.actual_start)} → ${jobDetailTime(operation.actual_end)}`;
    return `
      <div class="job-detail-operation">
        <span class="job-detail-operation-id">${escapeHtml(jobOperationName(operation))}</span>
        <span class="job-detail-operation-stage">${escapeHtml(operation.stage_name || `工艺 ${operation.stage_id}`)}</span>
        <span class="job-detail-operation-status ${operationStatus}">${escapeHtml(JOB_OPERATION_STATUS_TEXT[operationStatus])}</span>
        <span class="job-detail-operation-machine">${escapeHtml(jobMachineName(operation.machine_id))}</span>
        <span class="job-detail-operation-time">${escapeHtml(actualRange)}</span>
        <span class="job-detail-operation-energy">${jobDetailNumber(operation.processing_energy)} 能耗</span>
      </div>
    `;
  }).join("");
  const machineChips = relatedMachines.length > 0
    ? relatedMachines.map((machine) => `
        <span class="job-detail-machine-chip${machine.anomaly_type ? " alert" : ""}">
          ${escapeHtml(jobMachineName(machine.machine_id))}
          <small>${escapeHtml(
            machine.anomaly_type
              ? (DISPOSAL_METHOD_TEXT[machine.anomaly_type] || machine.anomaly_type)
              : (MACHINE_STATUS_TEXT[machine.status] || machine.status || "--"),
          )}</small>
        </span>
      `).join("")
    : '<span class="job-detail-muted">暂无设备关联</span>';
  const eventRows = events.length > 0
    ? events.slice(0, 8).map((event) => `
        <div class="job-detail-event">
          <span>${escapeHtml(jobDetailTime(event.timestamp))}</span>
          <strong>${escapeHtml(EVENT_TEXT[event.type] || event.type || "事件")}</strong>
          <small>${escapeHtml(jobDetailEventDescription(event))}</small>
        </div>
      `).join("")
    : '<span class="job-detail-muted">该作业暂无运行事件</span>';

  elements.jobDetailBody.innerHTML = `
    <div class="job-detail-hero">
      <div>
        <span class="job-detail-eyebrow">${escapeHtml(order?.order_id || "独立作业")}</span>
        <strong>${escapeHtml(label)}</strong>
        <small>${escapeHtml(stageLabel)} · ${escapeHtml(currentOperationText)}</small>
      </div>
      <span class="job-detail-status ${status}">${escapeHtml(statusText)}</span>
    </div>
    <div class="job-detail-progress">
      <div>
        <span>工序进度</span>
        <strong>${Number(job.completed_operations || 0)} / ${Number(job.operation_count || 0)}</strong>
      </div>
      <div class="job-detail-progress-track">
        <span style="width:${progress}%"></span>
      </div>
      <small>${job.remaining_operations || 0} 道待完成 · ${progress.toFixed(1)}%</small>
    </div>
    <div class="job-detail-stat-grid">
      <div><span>优先级</span><strong>${escapeHtml(String(job.priority ?? "--"))}</strong></div>
      <div><span>交期</span><strong>${escapeHtml(jobDetailTime(job.due_time))}</strong></div>
      <div><span>计划完成</span><strong>${escapeHtml(jobDetailTime(job.scheduled_end))}</strong></div>
      <div><span>实际完成</span><strong>${escapeHtml(jobDetailTime(job.completion_time))}</strong></div>
      <div><span>总能耗</span><strong>${jobDetailNumber(job.total_energy)}</strong></div>
      <div><span>交付成本</span><strong>${jobDetailNumber(job.delivery_penalty)}</strong></div>
    </div>
    <div class="job-detail-current">
      <div>
        <span>当前工序</span>
        <strong>${escapeHtml(currentOperationText)}</strong>
      </div>
      <div>
        <span>加工设备</span>
        <strong>${escapeHtml(jobMachineName(currentOperation?.machine_id))}</strong>
      </div>
      <div>
        <span>计划时间</span>
        <strong>${escapeHtml(
          currentOperation
            ? `${jobDetailTime(currentOperation.planned_start)} → ${jobDetailTime(currentOperation.planned_end)}`
            : "--",
        )}</strong>
      </div>
    </div>
    <section class="job-detail-section">
      <h3>工序明细 <small>${operations.length} 道</small></h3>
      <div class="job-detail-operation-list">
        ${operationRows || '<span class="job-detail-muted">暂无工序</span>'}
      </div>
    </section>
    <section class="job-detail-section">
      <h3>关联设备 <small>${machineAlerts} 台异常</small></h3>
      <div class="job-detail-machine-list">${machineChips}</div>
    </section>
    <section class="job-detail-section">
      <h3>订单与事件 <small>${payload.event_count || 0} 条作业事件</small></h3>
      <div class="job-detail-order-line">
        <span>${escapeHtml(order?.source || "独立")}</span>
        <strong>${escapeHtml(order?.order_id || "--")}</strong>
        <small>提交 ${escapeHtml(jobDetailTime(order?.submitted_at))} · 物料记录 ${materialEntries}</small>
      </div>
      <div class="job-detail-event-list">${eventRows}</div>
    </section>
  `;
}

function cancelOptionDetail(job) {
  const progress =
    `${job.completed_operations}/${job.operation_count} 道`;
  if (job.status === "canceled") {
    return job.canceled_at === null
      ? progress
      : `${progress} · T+${formatTime(job.canceled_at)} 已取消`;
  }
  if ((job.current_operations || []).length > 0) {
    const current = job.current_operations[0];
    return `O${operationDisplayIndex(current)} · M${current.machine_id} · ${progress}`;
  }
  return `等待加工 · ${progress}`;
}

function appendCancelOrderOptions(orders) {
  const section = document.createElement("section");
  section.className = "cancel-option-group";
  const heading = document.createElement("div");
  heading.className = "cancel-option-heading";
  const headingLabel = document.createElement("span");
  headingLabel.textContent = "订单号";
  const headingCount = document.createElement("span");
  headingCount.textContent = String(orders.length);
  heading.append(headingLabel, headingCount);
  section.append(heading);

  if (orders.length === 0) {
    const empty = document.createElement("div");
    empty.className = "job-group-empty";
    empty.textContent = "暂无订单";
    section.append(empty);
  }
  for (const order of orders) {
    const selectable = order.status !== "canceled";
    const row = document.createElement("label");
    row.className =
      `cancel-option-row${selectable ? "" : " disabled"}`;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = order.order_id;
    checkbox.disabled = !selectable;
    checkbox.className = "cancel-order-checkbox";
    checkbox.dataset.jobIds = JSON.stringify(order.job_ids || []);

    const copy = document.createElement("span");
    copy.className = "cancel-option-copy";
    const identity = document.createElement("strong");
    identity.textContent = order.order_id;
    const detail = document.createElement("span");
    detail.textContent =
      `${order.job_count || 0} 个作业 · ${orderStatusDetail(order)}`;
    copy.append(identity, detail);

    const state = document.createElement("span");
    state.className = "cancel-option-state";
    state.textContent = selectable
      ? ORDER_STATUS_TEXT[order.status] || order.status
      : "不可重复取消";
    row.append(checkbox, copy, state);
    section.append(row);
  }
  elements.cancelOrderOptions.append(section);
}

function appendCancelOptionGroup(label, jobs, selectable) {
  const section = document.createElement("section");
  section.className = "cancel-option-group";
  const heading = document.createElement("div");
  heading.className = "cancel-option-heading";
  const headingLabel = document.createElement("span");
  headingLabel.textContent = label;
  const headingCount = document.createElement("span");
  headingCount.textContent = String(jobs.length);
  heading.append(headingLabel, headingCount);
  section.append(heading);

  if (jobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "job-group-empty";
    empty.textContent = "暂无作业";
    section.append(empty);
  }
  for (const job of jobs) {
    const row = document.createElement("label");
    row.className =
      `cancel-option-row${selectable ? "" : " disabled"}`;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = String(job.job_id);
    checkbox.disabled = !selectable;
    checkbox.className = "cancel-job-checkbox";

    const copy = document.createElement("span");
    copy.className = "cancel-option-copy";
    const identity = document.createElement("strong");
    identity.textContent = `J${String(job.job_id).padStart(3, "0")}`;
    const detail = document.createElement("span");
    detail.textContent = cancelOptionDetail(job);
    copy.append(identity, detail);

    const state = document.createElement("span");
    state.className = "cancel-option-state";
    state.textContent = selectable
      ? JOB_STATUS_TEXT[job.status] || job.status
      : "不可重复取消";
    row.append(checkbox, copy, state);
    section.append(row);
  }
  elements.cancelJobOptions.append(section);
}

function selectedCancelJobIds() {
  return [
    ...elements.cancelJobOptions.querySelectorAll(
      ".cancel-job-checkbox:not(:disabled):checked",
    ),
  ].map((checkbox) => Number(checkbox.value));
}

function selectedCancelOrderIds() {
  return [
    ...elements.cancelOrderOptions.querySelectorAll(
      ".cancel-order-checkbox:not(:disabled):checked",
    ),
  ].map((checkbox) => checkbox.value);
}

function syncJobCheckboxesFromOrder(orderCheckbox) {
  const jobIds = JSON.parse(orderCheckbox.dataset.jobIds || "[]");
  for (const jobId of jobIds) {
    const jobCheckbox = elements.cancelJobOptions.querySelector(
      `.cancel-job-checkbox[value="${Number(jobId)}"]`,
    );
    if (jobCheckbox && !jobCheckbox.disabled) {
      jobCheckbox.checked = orderCheckbox.checked;
    }
  }
}

function syncOrderCheckboxStates() {
  for (const orderCheckbox of elements.cancelOrderOptions.querySelectorAll(
    ".cancel-order-checkbox:not(:disabled)",
  )) {
    const jobIds = JSON.parse(orderCheckbox.dataset.jobIds || "[]");
    const jobCheckboxes = jobIds
      .map((jobId) => elements.cancelJobOptions.querySelector(
        `.cancel-job-checkbox[value="${Number(jobId)}"]:not(:disabled)`,
      ))
      .filter(Boolean);
    if (jobCheckboxes.length === 0) {
      orderCheckbox.checked = false;
      orderCheckbox.indeterminate = false;
      continue;
    }
    const selectedCount = jobCheckboxes.filter(
      (checkbox) => checkbox.checked,
    ).length;
    orderCheckbox.checked = selectedCount === jobCheckboxes.length;
    orderCheckbox.indeterminate =
      selectedCount > 0 && selectedCount < jobCheckboxes.length;
  }
}

function updateCancelSelection() {
  syncOrderCheckboxStates();
  const selectedJobs = selectedCancelJobIds();
  const selectedOrders = selectedCancelOrderIds();
  const selectable = [
    ...elements.cancelJobOptions.querySelectorAll(
      ".cancel-job-checkbox:not(:disabled)",
    ),
  ];
  elements.cancelSelectionCount.textContent =
    `已选 ${selectedOrders.length} 个订单，${selectedJobs.length} 个作业`;
  elements.cancelSelectAll.checked =
    selectable.length > 0
    && selectedJobs.length === selectable.length;
  elements.cancelSelectAll.indeterminate =
    selectedJobs.length > 0 && selectedJobs.length < selectable.length;
  elements.confirmCancelJobs.disabled =
    app.cancelRequestPending
    || (selectedJobs.length === 0 && selectedOrders.length === 0)
    || app.status !== "running";
}

function openCancelDialog() {
  const processingJobs = app.jobStates.filter(
    (job) => job.status === "processing",
  );
  const completedJobs = app.jobStates.filter(
    (job) => job.status === "completed",
  );
  const canceledJobs = app.jobStates.filter(
    (job) => job.status === "canceled",
  );
  elements.cancelOrderOptions.replaceChildren();
  elements.cancelJobOptions.replaceChildren();
  appendCancelOrderOptions(app.orderBatches);
  appendCancelOptionGroup(
    "加工中作业",
    processingJobs,
    true,
  );
  appendCancelOptionGroup(
    "已完成作业",
    completedJobs,
    true,
  );
  appendCancelOptionGroup(
    "已取消作业",
    canceledJobs,
    false,
  );
  elements.cancelSelectAll.checked = false;
  elements.cancelSelectAll.indeterminate = false;
  elements.cancelSelectAll.disabled =
    processingJobs.length + completedJobs.length === 0
    && !app.orderBatches.some((order) => order.status !== "canceled");
  app.cancelRequestPending = false;
  updateCancelSelection();
  elements.cancelJobsDialog.showModal();
}

async function confirmCancelJobs() {
  if (app.cancelRequestPending) {
    return;
  }
  const jobIds = selectedCancelJobIds();
  const orderIds = selectedCancelOrderIds();
  if (jobIds.length === 0 && orderIds.length === 0) {
    return;
  }
  app.cancelRequestPending = true;
  updateCancelSelection();
  elements.confirmCancelJobs.textContent = "取消中...";
  try {
    const payload = { job_ids: jobIds };
    if (orderIds.length > 0) {
      payload.order_ids = orderIds;
    }
    payload.process_id = Number(app.activeProcessId);
    const response = await fetch("/api/jobs/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    elements.cancelJobsDialog.close();
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `取消作业或订单失败：${error.message}`;
  } finally {
    app.cancelRequestPending = false;
    elements.confirmCancelJobs.textContent = "确认取消";
    updateCancelSelection();
  }
}

function createPendingChip(operation) {
  const chip = document.createElement("span");
  chip.className = "pending-chip";
  chip.dataset.pendingKey = operationKey(
    operation.job_id,
    operation.operation_id,
  );
  chip.style.setProperty("--chip-hue", jobHue(operation.job_id));
  chip.textContent = operationDisplayName(operation);
  updatePendingChip(chip, operation);
  return chip;
}

function updatePendingChip(chip, operation) {
  chip.title =
    `待加工：${operationDisplayTitle(operation)} / `
    + `计划 ${operation.start_time}-${operation.end_time}`;
}

function replayPendingAnimation(chip, className, delay) {
  chip.classList.remove("pending-shift", "pending-enter");
  void chip.offsetWidth;
  chip.style.animationDelay = `${delay}ms`;
  chip.classList.add(className);
}

function addPendingLeaveAnimation(chip, queue) {
  const queueRect = queue.getBoundingClientRect();
  const chipRect = chip.getBoundingClientRect();
  const ghost = chip.cloneNode(true);
  ghost.classList.remove("pending-shift", "pending-enter");
  ghost.classList.add("pending-leaving");
  ghost.style.left = `${chipRect.left - queueRect.left}px`;
  ghost.style.top = `${chipRect.top - queueRect.top}px`;
  ghost.style.width = `${chipRect.width}px`;
  ghost.style.height = `${chipRect.height}px`;
  queue.append(ghost);
  window.setTimeout(() => ghost.remove(), 340);
}

function renderPendingQueues(plan, currentTime, force = false) {
  const renderNow = performance.now();
  if (
    !force
    && app.status === "running"
    && renderNow - app.lastPendingQueueRenderAt < 450
  ) {
    return;
  }
  app.lastPendingQueueRenderAt = renderNow;
  const queues = new Map();
  const activePlan = (
    app.status === "finished" || app.status === "failed"
  )
    ? []
    : plan || [];
  for (const operation of activePlan) {
    const isWaiting = (
      operation.status === "pending"
      || operation.status === "scheduled"
    );
    const hasStatus = (
      operation.status === "pending"
      || operation.status === "scheduled"
      || operation.status === "processing"
      || operation.status === "completed"
      || operation.status === "canceled"
    );
    if (
      (hasStatus && !isWaiting)
      || (!hasStatus && operation.start_time <= currentTime)
    ) {
      continue;
    }
    if (!queues.has(operation.machine_id)) {
      queues.set(operation.machine_id, []);
    }
    queues.get(operation.machine_id).push(operation);
  }

  for (const [machineId, lane] of app.lanes.entries()) {
    const pending = (queues.get(machineId) || []).sort(
      (left, right) => left.start_time - right.start_time,
    );
    const railWidth = lane.pendingQueue.clientWidth || 420;
    const chipWidth = 78 * (app.displayPercent / 100) + 6;
    const visibleCount = Math.max(
      1,
      Math.min(12, Math.floor((railWidth - 24) / chipWidth)),
    );
    const visibleOperations = pending.slice(0, visibleCount);
    const visibleKeys = visibleOperations.map((operation) =>
      operationKey(operation.job_id, operation.operation_id)
    );
    const signature = [
      ...visibleKeys,
      `count:${pending.length}`,
      `display:${app.displayPercent}`,
      `width:${railWidth}`,
    ].join("|");
    if (app.pendingSignatures.get(machineId) === signature) {
      for (const operation of visibleOperations) {
        const chip = lane.pendingQueue.querySelector(
          `[data-pending-key="${operationKey(
            operation.job_id,
            operation.operation_id,
          )}"]`,
        );
        if (chip) {
          updatePendingChip(chip, operation);
        }
      }
      continue;
    }
    const desiredKeys = new Set(visibleKeys);
    const oldChips = [
      ...lane.pendingQueue.querySelectorAll(
        ".pending-chip:not(.pending-leaving)",
      ),
    ];
    const oldIndexes = new Map(
      oldChips.map((chip, index) => [chip.dataset.pendingKey, index]),
    );
    const chipByKey = new Map(
      oldChips.map((chip) => [chip.dataset.pendingKey, chip]),
    );

    lane.pendingQueue
      .querySelectorAll(".pending-more, .pending-empty")
      .forEach((element) => element.remove());

    for (const chip of oldChips) {
      if (!desiredKeys.has(chip.dataset.pendingKey)) {
        addPendingLeaveAnimation(chip, lane.pendingQueue);
        chip.remove();
      }
    }

    visibleOperations.forEach((operation, index) => {
      const key = visibleKeys[index];
      let chip = chipByKey.get(key);
      const isNewChip = chip === undefined;
      if (isNewChip) {
        chip = createPendingChip(operation);
      } else {
        updatePendingChip(chip, operation);
      }
      lane.pendingQueue.append(chip);

      if (isNewChip) {
        replayPendingAnimation(chip, "pending-enter", index * 55);
      } else {
        const previousIndex = oldIndexes.get(key);
        if (previousIndex > index) {
          replayPendingAnimation(
            chip,
            "pending-shift",
            index * 45,
          );
        }
      }
    });

    if (visibleOperations.length === 0) {
      const empty = document.createElement("span");
      empty.className = "pending-empty";
      empty.textContent = "—";
      lane.pendingQueue.append(empty);
    } else if (pending.length > visibleCount) {
      const more = document.createElement("span");
      more.className = "pending-more";
      more.textContent = `+${pending.length - visibleCount}`;
      lane.pendingQueue.append(more);
    }
    app.pendingSignatures.set(machineId, signature);
  }
}

function eventDescription(event) {
  if (event.order_ids?.length) {
    return `订单 ${event.order_ids.join("、")} / 作业 ${event.job_ids?.join("、") || "-"}`;
  }
  if (event.order_id) {
    return `订单 ${event.order_id} / 作业 ${event.job_ids?.join("、") || "-"}`;
  }
  if (event.job_ids?.length) {
    return `作业 ${event.job_ids.join("、")}`;
  }
  if (event.type === "MaterialReplenishmentEvent") {
    const missing = (
      event.shortage_materials
      && Object.keys(event.shortage_materials).length > 0
    )
      ? event.shortage_materials
      : event.required_materials;
    return `${processDisplayName(event.stage_id)} / 设备 M${event.machine_id} / 缺少 ${materialNameList(missing)}`;
  }
  if (event.type === "MaterialRecoveryEvent") {
    const added = (
      event.added_materials
      && Object.keys(event.added_materials).length > 0
    )
      ? event.added_materials
      : event.replenishment_materials;
    return `${processDisplayName(event.stage_id)} / 设备 M${event.machine_id} / 补充 ${formatMaterialEventMap(added)}`;
  }
  if (event.type === "MachineAnomalyEvent") {
    const machineLabel = processLocalMachineDisplayId(
      event.machine_id,
      event.stage_id,
    );
    const details = [
      `${processDisplayName(event.stage_id)} / 设备 ${machineLabel} / ${machineAnomalyDisplayName(event.anomaly_type)}`,
    ];
    const actions = formatAffectedOperationActions(event.affected_operations);
    if (actions) {
      details.push(`处置：${actions}`);
    }
    if (event.requires_reoptimization) {
      details.push(
        `触发重调度：${reoptimizationMethodDisplay(
          event.reschedule_method,
          event.optimizer,
        )}`,
      );
    }
    return details.join(" / ");
  }
  if (event.type === "MachineRecoveryEvent") {
    const machineLabel = processLocalMachineDisplayId(
      event.machine_id,
      event.stage_id,
    );
    const duration = event.anomaly_duration ?? event.duration;
    const durationText = Number.isFinite(Number(duration))
      ? ` / 异常时长 ${formatTime(duration)}`
      : "";
    return `${processDisplayName(event.stage_id)} / 设备 ${machineLabel} / ${machineAnomalyDisplayName(event.anomaly_type)}${durationText}`
      + (
        event.reoptimization
          ? ` / 触发重调度：${reoptimizationMethodDisplay(
            event.reschedule_method,
            event.optimizer,
          )}`
          : ""
      );
  }
  if (event.job_id !== undefined && event.operation_id !== undefined) {
    return `作业 ${event.job_id} / S${event.stage_id ?? 1}-O${operationDisplayIndex(event)} / M${event.machine_id ?? "-"}`;
  }
  if (event.machine_id !== undefined) {
    return `机器 M${event.machine_id}`;
  }
  return "";
}

function formatMaterialEventMap(materials) {
  if (!materials || typeof materials !== "object") {
    return "";
  }
  return Object.entries(materials)
    .map(([materialId, quantity]) => {
      const info = materialDisplayInfo(materialId);
      return `${info.name} ${formatMaterialQuantity(quantity)}${info.unit}`;
    })
    .join("、");
}

function processDisplayName(stageId) {
  const process = app.processCatalog.find(
    (item) => Number(item.id) === Number(stageId),
  );
  return process?.name || `工艺${stageId || 1}`;
}

function machineAnomalyDisplayName(anomalyType) {
  return MACHINE_ANOMALY_BADGE_TEXT[anomalyType]
    || anomalyType
    || "未知异常";
}

function materialNameList(materials) {
  if (!materials || typeof materials !== "object") {
    return "";
  }
  return Object.keys(materials)
    .map((materialId) => materialDisplayInfo(materialId).name)
    .filter(Boolean)
    .join("、");
}

function formatAffectedOperationActions(affectedOperations) {
  if (!Array.isArray(affectedOperations)) {
    return "";
  }
  return affectedOperations.slice(0, 3).map((item) => {
    const label = `J${item.job_id}-O${item.operation_id}`;
    if (item.action === "moved") {
      return `${label} 由 M${item.original_machine} → M${item.target_machine}`;
    }
    if (item.action === "degraded") {
      return `${label} 降频延长 ${formatTime(item.delay)}`;
    }
    if (item.action === "delayed") {
      return `${label} 在 M${item.target_machine ?? item.machine_id} 延迟 ${formatTime(item.delay)}`;
    }
    return `${label} 在 M${item.machine_id ?? "-"} 中断`;
  }).join("；");
}

function formatReoptimizationMoves(reoptimization) {
  if (!reoptimization || typeof reoptimization !== "object") {
    return "";
  }
  const moves = reoptimization.moved_operations || [];
  if (!Array.isArray(moves) || moves.length === 0) {
    return "";
  }
  return moves.slice(0, 3).map((item) => (
    `J${item.job_id}-O${item.operation_id}：`
      + `M${item.old_machine_id ?? "-"} → M${item.new_machine_id}`
  )).join("；");
}

function reoptimizationMethodDisplay(method, optimizer) {
  const value = String(method || optimizer || "").toLowerCase();
  const display = {
    drl: "DRL",
    "drl-lns": "LNS",
    drl_lns: "LNS",
    hls: "HLS",
    iac: "IAC",
    influence_aware: "IAC",
    influenceawareconstruct: "IAC",
    construction: "IAC",
    greedy: "Greedy",
  };
  return display[value] || method || optimizer || "重调度";
}

function reoptimizationAnimationMethod(payload) {
  const optimizer = String(payload?.optimizer || "").toLowerCase();
  if (optimizer === "construction") {
    return reoptimizationMethodDisplay(
      payload?.construction_method,
      optimizer,
    );
  }
  return reoptimizationMethodDisplay(payload?.method, optimizer);
}

function machineAnomalyInsertSourceText(source) {
  return MACHINE_ANOMALY_INSERT_SOURCE_TEXT[source]
    || source
    || "设备异常";
}

function disposalMethodDisplayText(method) {
  return DISPOSAL_METHOD_TEXT[method] || method || "未确定";
}

function buildMachineAnomalyDisposalDetail(event, methodKey, affected) {
  if (methodKey === "no_action") {
    return "无需处理";
  }
  if (methodKey === "wait") {
    return affected
      ? `工序延迟，等待原机恢复 · ${affected}`
      : "工序延迟，等待原机恢复";
  }
  if (methodKey === "migrate") {
    return affected
      ? `工序迁移到其他机器 · ${affected}`
      : "工序迁移到其他机器 · 无替代机器时等待恢复";
  }
  if (methodKey === "reoptimize") {
    const scheduler = reoptimizationMethodDisplay(
      event.reschedule_method,
      event.optimizer,
    );
    return affected
      ? `触发重调度 ${scheduler} · ${affected}`
      : `触发重调度 ${scheduler}`;
  }
  if (methodKey === "degraded_continue") {
    const message = "设备降频继续加工，加工时间延长";
    return affected
      ? `${message} · ${affected}`
      : message;
  }
  return affected
    ? `${disposalMethodDisplayText(methodKey)} · ${affected}`
    : disposalMethodDisplayText(methodKey);
}

function knowledgeGraphBasisItems(decision, decisionSource) {
  const items = [];
  if (decisionSource === "类型映射") {
    const reasons = Array.isArray(decision.decision_reasons)
      ? decision.decision_reasons
      : [];
    if (reasons.length > 0) {
      items.push(`决策依据：${reasons.join("；")}`);
    } else {
      items.push("决策依据：直接按异常类型匹配处置方式");
    }
    return items;
  }

  const reasons = Array.isArray(decision.decision_reasons)
    ? decision.decision_reasons
    : [];
  if (reasons.length > 0) {
    items.push(`决策依据：${reasons.join("；")}`);
  }

  if (decision.severity_grade) {
    items.push(`严重等级：${decision.severity_grade}`);
  }

  const matchedCases = Array.isArray(decision.matched_cases)
    ? decision.matched_cases
    : [];
  const firstCase = matchedCases[0];
  if (firstCase) {
    const caseItem = firstCase;
    const caseLabel = caseItem.name || caseItem.case_id;
    if (caseLabel) {
      items.push(
        `参考案例：${caseLabel}${
          caseItem.severity_grade
            ? `（${caseItem.severity_grade}）`
            : ""
        }`,
      );
    }
  }

  return items.length > 0 ? items : ["知识图谱匹配"];
}

function remoteKnowledgeGraphBasisItems(kgSummary) {
  const items = [];
  if (kgSummary.severity_level) {
    items.push(
      `严重等级：${kgSummary.severity_level}`
        + (kgSummary.severity_name
          ? ` · ${kgSummary.severity_name}`
          : ""),
    );
  }
  if (kgSummary.case_id || kgSummary.case_name) {
    items.push(
      `匹配案例：${kgSummary.case_id || "-"}`
        + (kgSummary.case_name ? ` · ${kgSummary.case_name}` : ""),
    );
  }
  if (
    Number.isFinite(Number(kgSummary.checked_evidence_count))
    && Number(kgSummary.checked_evidence_count) > 0
  ) {
    items.push(
      `物理证据：${kgSummary.matched_evidence_count || 0}`
        + `/${kgSummary.checked_evidence_count} 项匹配`,
    );
  }
  for (const reason of [
    kgSummary.severity_basis,
    kgSummary.adjustment_reason,
    kgSummary.disposal_summary,
  ]) {
    if (reason) {
      items.push(String(reason));
    }
  }
  return items.length > 0 ? items : ["知识图谱已完成匹配"];
}

function buildMachineAnomalyEventMarkup(event) {
  const kgSummary = event.kg_summary;
  const decision = event.knowledge_decision || {};
  const methodKey = event.disposal_method || decision.recommended_method;
  const method = disposalMethodDisplayText(methodKey);
  const basisItems = kgSummary
    ? remoteKnowledgeGraphBasisItems(kgSummary)
    : knowledgeGraphBasisItems(decision, "类型映射");
  const source = machineAnomalyInsertSourceText(event.insert_source);
  const anomalyType = machineAnomalyDisplayName(event.anomaly_type);
  const processName = processDisplayName(event.stage_id);
  const machineLabel = event.machine_id !== undefined
    ? processLocalMachineDisplayId(event.machine_id, event.stage_id)
    : "未知设备";
  const affected = formatAffectedOperationActions(event.affected_operations);
  const disposalText = buildMachineAnomalyDisposalDetail(
    event,
    methodKey,
    affected,
  );

  return `
    <div class="anomaly-pipeline-card">
      <div class="anomaly-pipeline-step">
        <span class="anomaly-pipeline-step-label">异常检测</span>
        <div class="anomaly-pipeline-copy">
          <span class="anomaly-source-badge">${escapeHtml(source)}</span>
          <span>${escapeHtml(processName)} · ${escapeHtml(machineLabel)} · ${escapeHtml(anomalyType)}</span>
        </div>
      </div>
      <div class="anomaly-pipeline-step anomaly-kg-step">
        <span class="anomaly-pipeline-step-label">知识图谱</span>
        <div class="anomaly-pipeline-copy">
          <span class="anomaly-pipeline-method">${escapeHtml(method)}</span>
          <div class="anomaly-pipeline-basis-list">
            ${basisItems
              .map((item) => (
                `<div class="anomaly-pipeline-basis-item">${escapeHtml(item)}</div>`
              ))
              .join("")}
          </div>
          ${kgSummary ? `
            <button
              type="button"
              class="kg-inspect-btn"
              data-kg-event-id="${escapeHtml(event.id)}"
              data-kg-process-id="${escapeHtml(kgSummary.process_id || 1)}"
            >
              查看推理图谱
            </button>
          ` : ""}
        </div>
      </div>
      <div class="anomaly-pipeline-step">
        <span class="anomaly-pipeline-step-label">异常处置</span>
        <div class="anomaly-pipeline-copy">
          <span class="anomaly-disposal-method">${escapeHtml(disposalText)}</span>
        </div>
      </div>
    </div>
  `;
}

function addAnomalyEvent(event) {
  const empty = elements.anomalyList.querySelector(".empty-state");
  if (empty) {
    empty.remove();
  }

  const isMachineAnomaly = event.type === "MachineAnomalyEvent";
  const row = document.createElement(isMachineAnomaly ? "details" : "div");
  row.className = "event-row";
  if (
    event.type === "MaterialReplenishmentEvent"
    || event.type === "MaterialRecoveryEvent"
  ) {
    row.classList.add("material-event");
  }
  const typeLabel = EVENT_TEXT[event.type] || event.type;
  const kgSummary = event.kg_summary;
  const kgBlockHtml = kgSummary && event.type !== "MachineAnomalyEvent"
    ? `
      <div class="kg-anomaly-meta">
        <span class="kg-sev-badge ${escapeHtml(kgSummary.severity_level || "L2")}">${escapeHtml(kgSummary.severity_level || "")} ${escapeHtml(kgSummary.severity_name || "")}</span>
        <span class="kg-anomaly-case">${escapeHtml(kgSummary.case_name || kgSummary.fault_class || "")}</span>
        <button type="button" class="kg-inspect-btn" data-kg-event-id="${escapeHtml(event.id)}" data-kg-process-id="${escapeHtml(kgSummary.process_id || 1)}">查看推理图谱</button>
        ${kgSummary.severity_basis ? `<span class="kg-anomaly-basis">${escapeHtml(kgSummary.severity_basis)}</span>` : ""}
      </div>
    `
    : "";
  if (isMachineAnomaly) {
    row.classList.add("machine-anomaly-pipeline-row");
    row.open = true;
    const processName = processDisplayName(event.stage_id);
    const machineLabel = event.machine_id !== undefined
      ? processLocalMachineDisplayId(event.machine_id, event.stage_id)
      : "未知设备";
    const anomalyType = machineAnomalyDisplayName(event.anomaly_type);
    row.innerHTML = `
      <summary class="machine-anomaly-summary">
        <span class="event-time">T+${formatTime(event.timestamp)}</span>
        <i class="event-dot"></i>
        <span class="machine-anomaly-summary-copy">
          <strong>${escapeHtml(typeLabel)}</strong>
          <span>${escapeHtml(processName)} / 设备 ${escapeHtml(machineLabel)} / ${escapeHtml(anomalyType)}</span>
        </span>
      </summary>
      <div class="event-copy machine-anomaly-details">
        ${buildMachineAnomalyEventMarkup(event)}
      </div>
    `;
  } else {
    row.innerHTML = `
      <span class="event-time">T+${formatTime(event.timestamp)}</span>
      <i class="event-dot"></i>
      <div class="event-copy">
        <strong>${escapeHtml(typeLabel)}</strong>
        <span>${escapeHtml(eventDescription(event))}</span>
        ${kgBlockHtml}
      </div>
    `;
  }
  const kgBtn = row.querySelector(".kg-inspect-btn");
  if (kgBtn) {
    kgBtn.addEventListener("click", () => {
      const eid = Number(kgBtn.dataset.kgEventId);
      const pid = Number(kgBtn.dataset.kgProcessId || 1);
      window.KGPanel?.openEvent?.(eid, pid);
    });
  }
  elements.anomalyList.prepend(row);
  while (elements.anomalyList.children.length > 320) {
    elements.anomalyList.lastElementChild.remove();
  }

  app.anomalyCount += 1;
  elements.anomalyCount.textContent = app.anomalyCount;
}

function handleOperationEvent(event) {
  if (
    event.type !== "OperationStartEvent"
    && event.type !== "OperationFinishEvent"
  ) {
    return;
  }
  if (
    event.stage_id !== undefined
    && Number(event.stage_id) !== Number(app.activeProcessId)
  ) {
    return;
  }

  const key = operationKey(event.job_id, event.operation_id);
  let bar = app.bars.get(key);
  if (!bar) {
    bar = ensureBar({
      job_id: event.job_id,
      operation_id: event.operation_id,
      stage_id: event.stage_id,
      stage_operation_id: event.stage_operation_id,
      machine_id: event.machine_id,
      start_time: event.timestamp,
      end_time: event.timestamp + (event.processing_time || 0),
    });
  }

  if (event.type === "OperationStartEvent") {
    bar.dataset.start = event.timestamp;
    bar.dataset.end = event.timestamp + (event.processing_time || 0);
    bar.classList.remove("entering-current");
    void bar.offsetWidth;
    bar.classList.add("entering-current");
    window.setTimeout(
      () => bar.classList.remove("entering-current"),
      540,
    );
  } else {
    bar.dataset.end = event.timestamp;
  }
}

function setStatus(status) {
  app.status = status;
  elements.connectionStatus.className = `status-pill ${status}`;
  elements.connectionStatus.textContent = STATUS_TEXT[status] || status;
  elements.startButton.disabled =
    !app.datasetsReady
    || status === "running"
    || status === "paused"
    || status === "preparing"
    || status === "reoptimizing"
    || status === "animating";
  elements.datasetSelect.disabled =
    status === "running"
    || status === "paused"
    || status === "preparing"
    || status === "reoptimizing"
    || status === "animating";
  elements.reoptimizerSelect.disabled = status !== "running";
  elements.reoptimizeButton.disabled = status !== "running";
  elements.insertAnomalyButton.disabled =
    !app.anomalyHandlingEnabled || status !== "running";
  elements.manualJobInsertButton.disabled = status !== "running";
  elements.cancelJobsButton.disabled = status !== "running";
  elements.pauseButton.disabled =
    status !== "running" && status !== "paused";
  elements.stopButton.disabled =
    status !== "running"
    && status !== "paused"
    && status !== "reoptimizing"
    && status !== "animating";
  elements.pauseButton.textContent =
    status === "paused" ? "继续" : "暂停";
  updateReoptimizeButtonText();
  elements.startButton.textContent =
    ["finished", "stopped"].includes(status) ? "再次运行" : "开始运行";
  if (elements.cancelJobsDialog.open) {
    updateCancelSelection();
  }
  syncDetectionWithSimulation(status);
}

const REOPTIMIZERS = {
  greedy: {
    endpoint: "/api/reoptimize/greedy",
    label: "Greedy",
    buttonLabel: "Greedy 重调度",
    busyLabel: "Greedy 重调度中...",
    payload: {},
  },
  mofjsp: {
    endpoint: "/api/reoptimize/drl",
    label: "DRL",
    buttonLabel: "DRL 重调度",
    busyLabel: "DRL 重调度中...",
    payload: { num_samples: 1, seed: 0 },
  },
  lns: {
    endpoint: "/api/reoptimize/lns",
    label: "LNS",
    buttonLabel: "LNS 重调度",
    busyLabel: "LNS 重调度中...",
    payload: {
      num_samples: 2,
      seed: 42,
      timeout: 30,
    },
  },
  hls: {
    endpoint: "/api/reoptimize/hls",
    label: "HLS",
    buttonLabel: "HLS 重调度",
    busyLabel: "HLS 重调度中...",
    payload: { seed: 0, total_time_seconds: 20 },
  },
  influence_aware: {
    endpoint: "/api/reoptimize/iac",
    label: "IAC",
    buttonLabel: "IAC 重调度",
    busyLabel: "IAC 重调度中...",
    payload: { method: "InfluenceAwareConstruct" },
  },
};

function selectedReoptimizer() {
  return REOPTIMIZERS[elements.reoptimizerSelect.value]
    || REOPTIMIZERS.greedy;
}

function updateReoptimizeButtonText() {
  if (
    app.status === "reoptimizing"
    || app.status === "animating"
  ) {
    return;
  }
  const processName = currentProcessDefinition().name || "";
  elements.reoptimizeButton.textContent =
    `${selectedReoptimizer().buttonLabel}${processName ? ` · ${processName}` : ""}`;
}

function waitForAnimationFrame() {
  return new Promise((resolve) => {
    window.requestAnimationFrame(resolve);
  });
}

function pendingQueueSlotPoint(queue, index) {
  const queueRect = queue.getBoundingClientRect();
  const queueStyle = window.getComputedStyle(queue);
  const chipWidth = (
    Number.parseFloat(
      queueStyle.getPropertyValue("--pending-chip-width"),
    ) || 78
  );
  const gap = (
    Number.parseFloat(queueStyle.columnGap || queueStyle.gap) || 6
  );
  const paddingLeft = (
    Number.parseFloat(queueStyle.paddingLeft) || 0
  );
  const slotIndex = Math.max(0, Number(index) || 0);
  const x = Math.min(
    Math.max(
      queueRect.left + paddingLeft + chipWidth / 2
        + slotIndex * (chipWidth + gap),
      queueRect.left + 8,
    ),
    queueRect.right - 8,
  );
  return {
    x,
    y: queueRect.top + queueRect.height / 2,
  };
}

async function animateReoptimizationMoves(payload) {
  const moves = Array.isArray(payload.animation_moves)
    ? payload.animation_moves
    : [];
  if (!payload.animation_required || moves.length === 0) {
    setStatus("running");
    return { success: true, resumed: true, status: "running" };
  }

  app.reoptimizationAnimationRunning = true;
  setStatus("animating");
  await waitForAnimationFrame();
  await waitForAnimationFrame();

  const overlay = document.createElement("div");
  overlay.className = "reoptimization-move-overlay";
  const hud = document.createElement("div");
  hud.className = "reoptimization-move-hud";
  hud.setAttribute("role", "status");
  hud.setAttribute("aria-live", "polite");
  const hudTitle = document.createElement("strong");
  hudTitle.textContent =
    `${reoptimizationAnimationMethod(payload)} 重调度 · 工序队列移动`;
  const hudOperation = document.createElement("span");
  hudOperation.textContent = "正在准备队列移动动画...";
  const hudHint = document.createElement("small");
  hudHint.textContent = "运行保持暂停，全部移动完成后自动继续";
  hud.append(hudTitle, hudOperation, hudHint);
  overlay.append(hud);
  document.body.append(overlay);

  const highlightedQueues = new Set();
  const animations = [];
  try {
    for (const [index, move] of moves.entries()) {
      const fromMachineId = Number(
        move.from_queue_machine_id ?? move.from_machine_id
      );
      const toMachineId = Number(
        move.to_queue_machine_id ?? move.to_machine_id
      );
      if (
        !Number.isFinite(fromMachineId)
        || !Number.isFinite(toMachineId)
      ) {
        continue;
      }
      const fromLane = ensureLane(fromMachineId);
      const toLane = ensureLane(toMachineId);
      highlightedQueues.add(fromLane.pendingQueue);
      highlightedQueues.add(toLane.pendingQueue);
      fromLane.pendingQueue.classList.add(
        "reoptimization-queue-source"
      );
      toLane.pendingQueue.classList.add(
        "reoptimization-queue-target"
      );
      const fromLabel = materialAnomalyMachineLabel(fromMachineId);
      const toLabel = materialAnomalyMachineLabel(toMachineId);
      const operationLabel =
        `J${move.job_id}-O${move.operation_id}`;
      const fromQueueIndex = Number(move.from_queue_index || 0);
      const toQueueIndex = Number(move.to_queue_index || 0);
      animations.push(new Promise((resolve) => {
        window.setTimeout(() => {
          hudOperation.textContent =
            `${index + 1}/${moves.length} · ${operationLabel} · `
            + `${fromLabel} 队列 ${fromQueueIndex + 1} → `
            + `${toLabel} 队列 ${toQueueIndex + 1}`;
          const ghost = document.createElement("div");
          ghost.className = "reoptimization-move-ghost";
          ghost.style.setProperty("--move-hue", jobHue(move.job_id));
          ghost.textContent =
            `${operationLabel} ${fromLabel}#${fromQueueIndex + 1} → `
            + `${toLabel}#${toQueueIndex + 1}`;
          const fromPoint = pendingQueueSlotPoint(
            fromLane.pendingQueue,
            fromQueueIndex,
          );
          const toPoint = pendingQueueSlotPoint(
            toLane.pendingQueue,
            toQueueIndex,
          );
          const ghostWidth = 154;
          const startLeft = (
            fromPoint.x - ghostWidth / 2
          );
          const startTop = fromPoint.y - 14;
          const endLeft = toPoint.x - ghostWidth / 2;
          const endTop = toPoint.y - 14;
          ghost.style.left = `${startLeft}px`;
          ghost.style.top = `${startTop}px`;
          overlay.append(ghost);
          const distance = Math.hypot(
            endLeft - startLeft,
            endTop - startTop,
          );
          const duration = 620 + Math.min(360, distance * 0.45);
          const animation = ghost.animate(
            [
              {
                left: `${startLeft}px`,
                top: `${startTop}px`,
                opacity: 0,
                transform: "scale(0.82)",
                offset: 0,
              },
              {
                left: `${startLeft}px`,
                top: `${startTop}px`,
                opacity: 1,
                transform: "scale(1)",
                offset: 0.14,
              },
              {
                left: `${(startLeft + endLeft) / 2}px`,
                top: `${Math.min(startTop, endTop) - 32}px`,
                opacity: 1,
                transform: "scale(1.08)",
                offset: 0.56,
              },
              {
                left: `${endLeft}px`,
                top: `${endTop}px`,
                opacity: 0.18,
                transform: "scale(0.94)",
                offset: 1,
              },
            ],
            {
              duration,
              easing: "cubic-bezier(0.22, 0.75, 0.2, 1)",
              fill: "forwards",
            },
          );
          animation.finished
            .catch(() => {})
            .finally(() => {
              ghost.remove();
              resolve();
            });
        }, index * 85);
      }));
    }
    await Promise.all(animations);
    hudOperation.textContent = "队列调整完成，正在恢复正常运行...";
    await new Promise((resolve) => {
      window.setTimeout(resolve, 260);
    });
  } catch (error) {
    console.warn("Reoptimization move animation was skipped.", error);
  } finally {
    for (const queue of highlightedQueues) {
      queue.classList.remove(
        "reoptimization-queue-source",
        "reoptimization-queue-target",
      );
    }
    overlay.remove();
    app.reoptimizationAnimationRunning = false;
  }

  const response = await fetch(
    "/api/reoptimization-animation-complete",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        animation_id: payload.animation_id,
      }),
    },
  );
  const result = await response.json();
  if (!response.ok || !result.success) {
    throw new Error(
      result.error || `恢复正常运行失败：HTTP ${response.status}`,
    );
  }
  setStatus(result.status || "running");
  return result;
}

async function reoptimizeWithSelectedMethod() {
  const optimizer = selectedReoptimizer();
  elements.reoptimizeButton.disabled = true;
  elements.reoptimizerSelect.disabled = true;
  elements.reoptimizeButton.textContent = optimizer.busyLabel;
  try {
    const response = await fetch(optimizer.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...optimizer.payload,
        process_id: Number(app.activeProcessId),
        wait_for_animation: true,
      }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    await animateReoptimizationMoves(result);
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `${optimizer.label}重调度失败：${error.message}`;
  } finally {
    updateReoptimizeButtonText();
    elements.reoptimizeButton.disabled = app.status !== "running";
    elements.reoptimizerSelect.disabled = app.status !== "running";
  }
}

function syncSpeedSelect(speed) {
  const value = String(normalizeWebSpeed(speed));
  elements.speedSelect.value = value;
}

function normalizeWebSpeed(speed) {
  const numericSpeed = Number(speed);
  return [1, 2, 5].includes(numericSpeed) ? numericSpeed : 5;
}

function snapshotRequiresTimelineRebuild(snapshot) {
  if (app.planRevision === null) {
    return true;
  }
  return (snapshot.events || []).some((event) =>
    TIMELINE_REBUILD_EVENT_TYPES.has(event.type)
  );
}

function applySnapshot(snapshot) {
  if (app.generation !== null && app.generation !== snapshot.generation) {
    resetView();
  }
  app.generation = snapshot.generation;
  if (snapshot.selected_dataset?.id) {
    elements.datasetSelect.value = snapshot.selected_dataset.id;
  }
  app.speed = normalizeWebSpeed(snapshot.speed);
  if (snapshot.processes?.length) {
    syncProcessCatalog(snapshot.processes);
  }
  app.latestSnapshot = snapshot;
  app.processPlans = new Map(
    Object.entries(snapshot.process_plans || {}),
  );
  app.processMachineStates = new Map(
    Object.entries(snapshot.process_machine_states || {}),
  );
  if (snapshot.material_catalog) {
    app.materialCatalog = snapshot.material_catalog;
  }
  const serverTime = Number(snapshot.current_time || 0);
  if (
    snapshot.status === "running"
    || snapshot.status === "reoptimizing"
    || snapshot.status === "animating"
  ) {
    app.currentTime = Math.max(app.currentTime, serverTime);
  } else {
    app.currentTime = serverTime;
  }
  app.serverTime = serverTime;
  app.lastServerTime = app.currentTime;
  app.lastSyncAt = performance.now();
  syncSpeedSelect(snapshot.speed);
  const displayPercent = Number(snapshot.display_percent || 100);
  if (app.displayPercent !== displayPercent) {
    applyDisplayPercent(displayPercent);
  }

  updateHorizon(Number(snapshot.horizon || 100));
  const timelineRebuildRequired =
    snapshotRequiresTimelineRebuild(snapshot);
  const planRevisionChanged =
    app.planRevision !== snapshot.plan_revision;
  if (timelineRebuildRequired) {
    app.planRevision = snapshot.plan_revision;
    renderActiveProcessSchedule();
  } else {
    app.planRevision = snapshot.plan_revision;
    const processId = String(app.activeProcessId);
    const activePlan = app.processPlans.get(processId)
      || snapshot.plan
      || [];
    const activeMachineStates = app.processMachineStates.get(processId)
      || snapshot.machine_states
      || [];
    syncTransportPlan(activePlan);
    updateMachineStates(activeMachineStates);
    renderPendingQueues(
      activePlan,
      snapshot.current_time,
      planRevisionChanged
      || ["finished", "failed", "stopped"].includes(snapshot.status),
    );
  }
  renderAxis();
  renderOrderBatches(snapshot.order_batches);
  renderJobStates(snapshot.job_states);
  if (app.activeTab === "material-board") {
    renderMaterialInventoryBoard();
  }

  for (const event of snapshot.events) {
    if (MATERIAL_ANOMALY_EVENT_TYPES.has(event.type)) {
      handleMaterialAnomalyEvent(event);
    }
    handleOperationEvent(event);
    if (ANOMALY_LIST_EVENT_TYPES.has(event.type)) {
      addAnomalyEvent(event);
    }
  }
  refreshMaterialAnomalyLanes(app.currentTime);
  refreshProcessTabAlerts();
  app.after = snapshot.next_event_index;

  elements.currentTime.textContent = formatTime(app.currentTime);
  elements.clockReadout.textContent = `T+${String(Math.round(app.currentTime)).padStart(4, "0")}`;
  elements.makespan.textContent = snapshot.makespan || "--";
  elements.finishedJobs.textContent = `${snapshot.finished_jobs} / ${snapshot.total_jobs}`;
  elements.totalEnergy.textContent =
    snapshot.objectives?.energy === undefined
      ? "--"
      : String(Math.round(Number(snapshot.objectives.energy)));
  elements.deliveryPenalty.textContent =
    snapshot.objectives?.penalty === undefined
      ? "--"
      : String(Math.round(Number(snapshot.objectives.penalty)));
  setStatus(snapshot.status);
  refreshBarStates(app.currentTime);
  renderPlayhead();
  syncAutoJobSubmission(snapshot.auto_job_submission);
  syncAutoMachineAnomaly(snapshot.auto_machine_anomaly);
  syncAnomalyHandling(snapshot.anomaly_handling);

  elements.errorBanner.classList.toggle("hidden", !snapshot.error);
  if (snapshot.error) {
    elements.errorBanner.textContent = snapshot.error;
  }
  window.KGPanel?.syncMachineStates?.(snapshot);
}

async function poll() {
  try {
    const response = await fetch(`/api/state?after=${app.after}`, {
      cache: "no-store",
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    applySnapshot(await response.json());
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = `无法连接服务：${error.message}`;
  } finally {
    if (!["finished", "failed", "stopped"].includes(app.status)) {
      pollTimer = window.setTimeout(poll, 200);
    }
  }
}

async function startSimulation() {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
  }
  resetView();
  app.datasetsReady = true;
  elements.startButton.disabled = true;
  const datasetId = elements.datasetSelect.value;
  if (!datasetId) {
    elements.startButton.disabled = false;
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = "请先选择数据源。";
    return;
  }
  try {
    const response = await fetch("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: datasetId }),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const result = await response.json();
    setStatus(result.status);
    pollTimer = window.setTimeout(poll, 100);
  } catch (error) {
    elements.startButton.disabled = false;
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = `启动失败：${error.message}`;
  }
}

async function loadDatasets() {
  try {
    const response = await fetch("/api/datasets", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const result = await response.json();
    app.datasetCatalog = result.datasets || [];
    populateManagementDatasetOptions();
    elements.datasetSelect.replaceChildren();
    for (const dataset of result.datasets) {
      const option = document.createElement("option");
      option.value = dataset.id;
      option.textContent = datasetDisplayLabel(dataset);
      option.title = dataset.id;
      option.selected = dataset.id === result.default_dataset;
      elements.datasetSelect.append(option);
    }
    const selectedDataset = app.datasetCatalog.find(
      (dataset) => dataset.id === (result.default_dataset || elements.datasetSelect.value),
    );
    if (selectedDataset) {
      syncProcessCatalog(selectedDataset.processes || []);
    }
    app.datasetsReady = true;
    setStatus(app.status);
    poll();
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = `读取数据源失败：${error.message}`;
  }
}

async function changeSpeed() {
  const speed = Number(elements.speedSelect.value);
  try {
    const response = await fetch("/api/speed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ speed }),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    app.speed = speed;
    app.lastServerTime = app.currentTime;
    app.lastSyncAt = performance.now();
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = `调整倍速失败：${error.message}`;
  }
}

async function togglePause() {
  if (app.status !== "running" && app.status !== "paused") {
    return;
  }
  const paused = app.status === "running";
  elements.pauseButton.disabled = true;
  elements.pauseButton.textContent =
    paused ? "暂停中..." : "恢复中...";
  try {
    const response = await fetch("/api/pause", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paused }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    setStatus(result.status);
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `${paused ? "暂停" : "继续"}失败：${error.message}`;
    setStatus(app.status);
  }
}

async function stopSimulation() {
  if (
    app.status !== "running"
    && app.status !== "paused"
    && app.status !== "reoptimizing"
    && app.status !== "animating"
  ) {
    return;
  }
  elements.stopButton.disabled = true;
  elements.stopButton.textContent = "停止中...";
  try {
    const response = await fetch("/api/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    setStatus(result.status);
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `停止失败：${error.message}`;
    setStatus(app.status);
  } finally {
    elements.stopButton.textContent = "停止";
  }
}

async function changeAutoJobSubmission() {
  const enabled = elements.autoJobSubmit.checked;
  try {
    const response = await fetch("/api/auto-job-submission", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    syncAutoJobSubmission(result.auto_job_submission);
  } catch (error) {
    elements.autoJobSubmit.checked = !enabled;
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `设置自动插单失败：${error.message}`;
  }
}

async function changeAutoMachineAnomaly() {
  if (!app.anomalyHandlingEnabled) {
    elements.autoMachineAnomaly.checked = false;
    return;
  }
  const enabled = elements.autoMachineAnomaly.checked;
  try {
    const response = await fetch("/api/auto-machine-anomaly", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    syncAutoMachineAnomaly(result.auto_machine_anomaly);
  } catch (error) {
    elements.autoMachineAnomaly.checked = !enabled;
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `设置自动插入异常失败：${error.message}`;
  }
}

async function insertJobsManually() {
  elements.manualJobInsertButton.disabled = true;
  elements.manualJobInsertButton.textContent = "插单中...";
  try {
    const response = await fetch("/api/jobs/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        seed: Math.floor(Math.random() * 1_000_000_000),
        process_id: Number(app.activeProcessId),
      }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `手动插单失败：${error.message}`;
  } finally {
    elements.manualJobInsertButton.textContent = "手动插单";
    elements.manualJobInsertButton.disabled = app.status !== "running";
  }
}

function populateAnomalyProcesses(select, selectedValue) {
  select.replaceChildren();
  for (const process of app.processCatalog) {
    const option = document.createElement("option");
    option.value = String(process.id);
    option.textContent = process.name || `工艺 ${process.id}`;
    select.append(option);
  }
  if (selectedValue && [...select.options].some(
    (option) => option.value === String(selectedValue),
  )) {
    select.value = String(selectedValue);
  }
}

function machinesForProcess(processId) {
  const key = String(processId);
  return app.processMachineStates.get(key)
    || app.machineStates.filter(
      (machine) => String(machine.stage_id ?? 1) === key,
    );
}

function populateAnomalyMachines(
  select = elements.anomalyMachineSelect,
  processId = elements.anomalyProcessSelect.value,
  selectedValue = select.value,
) {
  select.replaceChildren();
  for (const machine of machinesForProcess(processId)) {
    const option = document.createElement("option");
    option.value = String(machine.id);
    option.textContent = `M${machine.local_id ?? machine.id}`;
    option.title =
      `全局机器 ${machine.id} · 工艺 ${machine.stage_id ?? 1}`;
    option.disabled = machine.status === "failed"
      || machine.status === "repairing";
    select.append(option);
  }

  const options = [...select.options];
  const preferred = options.find(
    (option) => option.value === selectedValue && !option.disabled,
  ) || options.find((option) => !option.disabled);
  if (preferred) {
    select.value = preferred.value;
  }
  if (select === elements.anomalyMachineSelect) {
    elements.confirmAnomaly.disabled = !preferred;
  }
}

function syncAnomalyMachineAvailability() {
  const machineById = new Map(
    machinesForProcess(elements.anomalyProcessSelect.value).map(
      (machine) => [String(machine.id), machine],
    ),
  );
  for (const option of elements.anomalyMachineSelect.options) {
    const machine = machineById.get(option.value);
    option.disabled = !machine
      || machine.status === "failed"
      || machine.status === "repairing";
  }
  const selected = elements.anomalyMachineSelect.selectedOptions[0];
  if (!selected || selected.disabled) {
    const available = [...elements.anomalyMachineSelect.options].find(
      (option) => !option.disabled,
    );
    if (available) {
      elements.anomalyMachineSelect.value = available.value;
    }
  }
  elements.confirmAnomaly.disabled =
    !elements.anomalyMachineSelect.selectedOptions[0]
    || elements.anomalyMachineSelect.selectedOptions[0].disabled;
}

function openAnomalyDialog() {
  if (!app.anomalyHandlingEnabled || app.status !== "running") {
    return;
  }
  populateAnomalyProcesses(
    elements.anomalyProcessSelect,
    app.activeProcessId,
  );
  populateAnomalyMachines();
  elements.anomalyDialog.showModal();
}

async function insertMachineAnomaly() {
  const machineId = Number(elements.anomalyMachineSelect.value);
  const processId = Number(elements.anomalyProcessSelect.value);
  if (
    !Number.isFinite(machineId)
    || !Number.isFinite(processId)
  ) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = "请选择有效的工艺和机器编号。";
    return;
  }

  elements.confirmAnomaly.disabled = true;
  elements.confirmAnomaly.textContent = "知识图谱分析中...";
  try {
    const response = await fetch("/api/anomalies/machine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        process_id: processId,
        machine_id: machineId,
        insert_source: "manual",
      }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || `HTTP ${response.status}`);
    }
    elements.anomalyDialog.close();
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent =
      `插入设备异常失败：${error.message}`;
  } finally {
    elements.confirmAnomaly.textContent = "分析并插入异常";
    if (elements.anomalyDialog.open) {
      syncAnomalyMachineAvailability();
    }
  }
}

function animateTimeline(now) {
  if (app.status === "running" && now - app.lastFrameRenderAt >= 16) {
    const estimatedTime =
      app.lastServerTime
      + ((now - app.lastSyncAt) / 1000) * app.speed;
    if (estimatedTime > app.currentTime) {
      app.currentTime = estimatedTime;
      elements.currentTime.textContent = formatTime(app.currentTime);
      elements.clockReadout.textContent =
        `T+${String(Math.round(app.currentTime)).padStart(4, "0")}`;
      refreshBarStates(app.currentTime);
      if (now - app.lastAxisRenderAt >= 100) {
        renderAxis();
        app.lastAxisRenderAt = now;
      }
    }
    app.lastFrameRenderAt = now;
  }
  window.requestAnimationFrame(animateTimeline);
}

async function changeDisplayPercent() {
  const displayPercent = Number(elements.displaySelect.value);
  applyDisplayPercent(displayPercent);
  try {
    const response = await fetch("/api/display-percent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_percent: displayPercent }),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
  } catch (error) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = `调整显示比例失败：${error.message}`;
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

renderAxis();
setStatus("idle");
setGlobalControlsExpanded(false);
syncAnomalyHandling({ enabled: false });
document.addEventListener("click", (event) => {
  const field = event.target.closest(".model-test-field");
  if (!field || !field.querySelector(".checkbox-select-all-button")) {
    return;
  }
  if (
    event.target.closest(".checkbox-select-all-button")
    || event.target.closest(".model-test-checkbox-list")
  ) {
    return;
  }
  // Prevent the outer <label> from forwarding title/description clicks to
  // the first labelable child, which is the select-all button.
  event.preventDefault();
}, true);
document.addEventListener("click", (event) => {
  const button = event.target.closest(".checkbox-select-all-button");
  if (!button) {
    return;
  }
  const container = document.getElementById(button.dataset.target);
  if (!container) {
    return;
  }
  const checkboxes = [...container.querySelectorAll("input.option-checkbox")];
  const allChecked = checkboxes.length > 0
    && checkboxes.every((checkbox) => checkbox.checked);
  for (const checkbox of checkboxes) {
    checkbox.checked = !allChecked;
  }
  button.textContent = allChecked ? "全选" : "取消全选";
});
elements.scheduleTab.addEventListener(
  "click",
  () => setDashboardTab("schedule"),
);
elements.machineBoardTab.addEventListener(
  "click",
  () => setDashboardTab("machine-board"),
);
elements.materialBoardTab.addEventListener(
  "click",
  () => setDashboardTab("material-board"),
);
elements.kgBoardTab?.addEventListener(
  "click",
  () => setDashboardTab("kg-board"),
);
elements.startButton.addEventListener("click", startSimulation);
elements.autoJobSubmit.addEventListener(
  "change",
  changeAutoJobSubmission,
);
elements.autoMachineAnomaly.addEventListener(
  "change",
  changeAutoMachineAnomaly,
);
elements.manualJobInsertButton.addEventListener(
  "click",
  insertJobsManually,
);
elements.monitorViewButton.addEventListener(
  "click",
  () => setActivePage("monitor"),
);
elements.modelTestViewButton.addEventListener(
  "click",
  () => setActivePage("model-test"),
);
elements.managementEfficiencyViewButton.addEventListener(
  "click",
  () => setActivePage("management-efficiency"),
);
elements.managementOpenDatasets.addEventListener(
  "click",
  openManagementDatasetsDialog,
);
elements.managementDatasetsDialogClose.addEventListener(
  "click",
  () => elements.managementDatasetsDialog.close(),
);
elements.managementDatasetsDialogCancel.addEventListener(
  "click",
  () => elements.managementDatasetsDialog.close(),
);
elements.managementDatasetsDialogConfirm.addEventListener("click", () => {
  if (app.managementDraftDatasetIds.size === 0) {
    elements.errorBanner.classList.remove("hidden");
    elements.errorBanner.textContent = "请至少选择一个测试数据集。";
    return;
  }
  app.managementSelectedDatasetIds = new Set(
    app.managementDraftDatasetIds
  );
  updateManagementDatasetSelectionSummary();
  elements.managementDatasetsDialog.close();
});
elements.managementDatasetSearch.addEventListener(
  "input",
  renderManagementDatasetDialogList,
);
elements.managementDatasetSelectAll.addEventListener("change", () => {
  const visibleCheckboxes = [
    ...elements.managementDatasetsDialogList.querySelectorAll(
      "input[type='checkbox']"
    ),
  ];
  for (const checkbox of visibleCheckboxes) {
    checkbox.checked = elements.managementDatasetSelectAll.checked;
    if (checkbox.checked) {
      app.managementDraftDatasetIds.add(checkbox.value);
    } else {
      app.managementDraftDatasetIds.delete(checkbox.value);
    }
  }
  updateManagementDatasetSelectionSummary();
  updateManagementDatasetSelectAllState();
});
elements.runManagementEfficiencyButton.addEventListener(
  "click",
  runManagementEfficiencyComparison,
);
elements.anomalyModelTab?.addEventListener(
  "click",
  () => setModelTestTab("anomaly"),
);
elements.motorModelTab?.addEventListener(
  "click",
  () => setModelTestTab("motor"),
);
elements.screwModelTab?.addEventListener(
  "click",
  () => setModelTestTab("screw"),
);
for (const spec of LOCAL_INFERENCE_UI_SPECS) {
  spec.tab?.addEventListener(
    "click",
    () => setModelTestTab(spec.kind),
  );
  spec.runButton?.addEventListener(
    "click",
    () => runLocalInferenceModelTest(spec.kind, spec),
  );
  spec.suiteButton?.addEventListener(
    "click",
    () => runLocalInferenceSuiteTest(spec.kind, spec),
  );
}
elements.hlsModelTab.addEventListener(
  "click",
  () => setModelTestTab("hls"),
);
elements.lnsModelTab.addEventListener(
  "click",
  () => setModelTestTab("lns"),
);
elements.constructionModelTab.addEventListener(
  "click",
  () => setModelTestTab("construction"),
);
elements.kgModelTab?.addEventListener(
  "click",
  () => setModelTestTab("kg"),
);
elements.anomalyTestDatasetSelect.addEventListener("change", () => {
  const processId = Number(elements.anomalyTestDatasetSelect.value || 1);
  resetModelTestResult();
  setModelTestStatus("等待测试", "idle");
  void loadAnomalyTestContext(processId).catch((error) => {
    elements.anomalyTestModelName.textContent = "检测服务不可用";
    elements.anomalyTestModelArtifact.textContent = error.message;
  });
});
elements.anomalyTestMachineSelect.addEventListener("change", () => {
  updateAnomalyMachineTimeRange();
  resetModelTestResult();
  setModelTestStatus("等待测试", "idle");
});
elements.runAnomalyModelTestButton.addEventListener(
  "click",
  runAnomalyModelTest,
);
elements.runMotorModelTestButton?.addEventListener(
  "click",
  () => runLocalInferenceModelTest("motor"),
);
elements.runMotorSuiteTestButton?.addEventListener(
  "click",
  () => runLocalInferenceSuiteTest("motor"),
);
elements.runScrewModelTestButton?.addEventListener(
  "click",
  () => runLocalInferenceModelTest("screw"),
);
elements.runScrewSuiteTestButton?.addEventListener(
  "click",
  () => runLocalInferenceSuiteTest("screw"),
);
elements.runHlsModelTestButton.addEventListener(
  "click",
  runHlsModelTest,
);
elements.runLnsModelTestButton.addEventListener(
  "click",
  runLnsModelTest,
);
elements.runConstructionModelTestButton.addEventListener(
  "click",
  runConstructionModelTest,
);
elements.clearModelTestResultButton.addEventListener("click", () => {
  resetModelTestResult();
  setModelTestStatus("等待测试", "idle");
});
elements.insertAnomalyButton.addEventListener("click", openAnomalyDialog);
elements.anomalyDialogClose.addEventListener(
  "click",
  () => elements.anomalyDialog.close(),
);
elements.anomalyDialogDismiss.addEventListener(
  "click",
  () => elements.anomalyDialog.close(),
);
elements.anomalyProcessSelect.addEventListener(
  "change",
  () => populateAnomalyMachines(),
);
elements.confirmAnomaly.addEventListener(
  "click",
  insertMachineAnomaly,
);
elements.cancelJobsButton.addEventListener("click", openCancelDialog);
elements.cancelDialogClose.addEventListener(
  "click",
  () => elements.cancelJobsDialog.close(),
);
elements.cancelDialogDismiss.addEventListener(
  "click",
  () => elements.cancelJobsDialog.close(),
);
elements.cancelSelectAll.addEventListener("change", () => {
  for (const checkbox of elements.cancelOrderOptions.querySelectorAll(
    ".cancel-order-checkbox:not(:disabled)",
  )) {
    checkbox.checked = elements.cancelSelectAll.checked;
  }
  for (const checkbox of elements.cancelJobOptions.querySelectorAll(
    ".cancel-job-checkbox:not(:disabled)",
  )) {
    checkbox.checked = elements.cancelSelectAll.checked;
  }
  updateCancelSelection();
});
elements.cancelOrderOptions.addEventListener("change", (event) => {
  if (event.target.classList.contains("cancel-order-checkbox")) {
    syncJobCheckboxesFromOrder(event.target);
  }
  updateCancelSelection();
});
elements.cancelJobOptions.addEventListener(
  "change",
  updateCancelSelection,
);
elements.orderListToggle?.addEventListener("click", () => {
  const expanded =
    elements.orderListToggle.getAttribute("aria-expanded") !== "false";
  setOrderListExpanded(!expanded);
});
elements.jobListToggle?.addEventListener("click", () => {
  const expanded =
    elements.jobListToggle.getAttribute("aria-expanded") !== "false";
  setJobListExpanded(!expanded);
});
elements.jobDetailToggle?.addEventListener("click", () => {
  const expanded =
    elements.jobDetailToggle.getAttribute("aria-expanded") !== "false";
  setJobDetailExpanded(!expanded);
});
elements.jobList.addEventListener("click", (event) => {
  const row = event.target.closest(".job-row");
  if (!row || !elements.jobList.contains(row)) {
    return;
  }
  selectJob(row.dataset.jobId);
});
elements.jobList.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") {
    return;
  }
  const row = event.target.closest(".job-row");
  if (!row || !elements.jobList.contains(row)) {
    return;
  }
  event.preventDefault();
  selectJob(row.dataset.jobId);
});
elements.confirmCancelJobs.addEventListener(
  "click",
  confirmCancelJobs,
);
elements.pauseButton.addEventListener("click", togglePause);
elements.stopButton.addEventListener("click", stopSimulation);
elements.toggleGlobalControls?.addEventListener("click", () => {
  const expanded =
    elements.toggleGlobalControls.getAttribute("aria-expanded") === "true";
  setGlobalControlsExpanded(!expanded);
});
elements.reoptimizeButton.addEventListener(
  "click",
  reoptimizeWithSelectedMethod,
);
elements.reoptimizerSelect.addEventListener(
  "change",
  updateReoptimizeButtonText,
);
elements.datasetSelect.addEventListener("change", () => {
  const dataset = app.datasetCatalog.find(
    (item) => item.id === elements.datasetSelect.value,
  );
  if (dataset) {
    syncProcessCatalog(dataset.processes || []);
  }
  clearDetectionStream();
});
elements.speedSelect.addEventListener("change", changeSpeed);
elements.displaySelect.addEventListener("change", changeDisplayPercent);
window.addEventListener("resize", () => {
  resizeMachineCharts();
  resizeManagementGanttCharts();
  resizeHlsGanttChart();
  resizeAnomalyTestCharts();
  app.localInferenceAccuracyChartInstance?.resize();
  if (app.batchComparisonCharts.length > 0) {
    for (const chart of app.batchComparisonCharts) {
      chart.resize();
    }
  }
});
elements.timelineBody.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown" || event.key === "PageDown") {
    event.preventDefault();
    elements.timelineBody.scrollBy({
      top: elements.timelineBody.clientHeight * 0.8,
      behavior: "smooth",
    });
  } else if (event.key === "ArrowUp" || event.key === "PageUp") {
    event.preventDefault();
    elements.timelineBody.scrollBy({
      top: -elements.timelineBody.clientHeight * 0.8,
      behavior: "smooth",
    });
  }
});
enableTimelineWheelScroll();
window.requestAnimationFrame(animateTimeline);
loadDatasets();
void loadConstructionMethods();

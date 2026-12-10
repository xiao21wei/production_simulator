# DRL-LNS 代码说明

学习增强大规模邻域搜索（DRL-LNS）求解多目标柔性作业车间调度（MO-FJSP）。主方法 **DRL+LNS(DRL)** 在 DRL 初始解基础上，以混合修复（启发式 + DRL）与 DRL 接受头执行 300 s LNS 搜索。

## 目录结构

```
DRL-LNS/
├── run_ml_lns.py          # 批量评测入口（FIFO 基线 → 初始解 → LNS → 指标）
├── test.py                # 单实例调度规则与 DRL/启发式构解
├── train.py               # PPO 构解策略训练
├── train_lns.py           # LNS 修复/接受策略行为克隆训练
├── PPO_model.py           # 构解阶段 HGNN-PPO 网络
├── compare_results.py     # 单次 xlsx 与基线对比
├── validate.py            # 训练期验证集评估
├── config.json            # 构解环境/模型/训练超参
├── config_lns_*.json      # LNS 评测配置（1508 / datasets 等）
├── common/                # 静态实例数据结构
├── env/                   # Gym 构解环境 + LNS 局部修复环境
├── eval/                  # 快速仿真、指标、解编码
├── graph/                 # HGNN / LNS-HGNN 编码器
├── lns/                   # destroy–repair–accept 核心
├── scripts/               # 批量 benchmark 与报告脚本
└── utils/                 # 配置读写、实例生成、调试工具
```

## 快速开始

```bash
# 单组评测（DRL+LNS(DRL)，300 s，datasets）
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_parallel \
  --time_limit_sec 300 \
  --baseline_xlsx ../results.xlsx \
  --parallel_workers 32

# 五组统一报告
python scripts/report_unified_benchmark.py --skip-baseline --tag datasets \
  --only  save/ml_lns_results_datasets_w111_t300_only \
  --budget save/ml_lns_results_datasets_w111_t300_budget \
  --safe   save/ml_lns_results_datasets_w111_t300_safe \
  --parallel save/ml_lns_results_datasets_w111_t300_parallel \
  --random save/ml_lns_results_datasets_w111_t300_random_safe
```

---

## 根目录模块

### `run_ml_lns.py`

| 函数 | 作用 |
|------|------|
| `_load_configs` | 加载 `config.json` 与 LNS JSON 配置 |
| `_instance_seed` | 由文件路径 + 全局种子生成确定性实例种子 |
| `_list_raw_files` | 递归收集 `raw_dir` 下全部 `.fjs` |
| `_make_env` | 为单实例创建 `fjsp-v0` Gym 环境 |
| `_load_model` | 加载 PPO 构解 checkpoint |
| `_trusted_pick` | 在 init/LNS/elite 候选中按 FIFO 比值欧氏距离选最终解 |
| `run_single_instance` | 单实例完整流水线：FIFO 基线 → 初始解 → LNS → 指标 |
| `_device_to_str` | 将 `torch.device` 转为字符串供多进程序列化 |
| `_run_instance_task` | `ProcessPoolExecutor` 可 pickle 的 worker 入口 |
| `_print_row_progress` | 打印 `[k/n] file FIFO(...) Init(...) LNS(...)` 进度行 |
| `_save_rows` | 增量写入 xlsx/csv |
| `_run_instances_serial` | 串行跑完全部实例 |
| `_run_instances_parallel` | 多进程并行跑实例 |
| `main` | CLI：解析参数、加载模型/策略、调度 serial/parallel |

### `test.py`

| 函数 | 作用 |
|------|------|
| `setup_seed` | 固定 PyTorch/NumPy/Python 随机种子 |
| `main` | 多规则（FIFO/MOR/MWKR/DRL/NSGA）批量评测并导出 Excel |
| `schedule` | DRL 策略 rollout 至终止；按 FIFO 比值或膝点选最优 batch |
| `schedule_fifo` | FIFO 表调度；有 `inst` 时走 `FastScheduleEvaluator` |
| `schedule_mor` | 最多剩余工序优先（MOR） |
| `schedule_mwkr` | 最大剩余工时优先（MWKR） |
| `schedule_nsga2` / `schedule_nsga3` | 优先级编码上的 NSGA-II/III 元启发式 |
| `get_fifo_initial_solution` | 生成 FIFO `ScheduleSolution`（推荐传入 `inst`） |
| `get_random_initial_solution` | 随机机器 + 随机工序排列 |
| `get_drl_initial_solution` | DRL 多次采样构解并返回最优解 |

### `train.py`

| 函数 | 作用 |
|------|------|
| `relative_improvement` | 相对改进率 |
| `setup_seed` | 训练随机种子 |
| `main` | PPO 构解策略主训练循环 |

### `train_lns.py`

| 函数 | 作用 |
|------|------|
| `_list_instances` | 收集 `(raw, add)` 实例路径对 |
| `_heuristic_rollout_steps` | 从启发式修复记录 BC 样本 |
| `_fifo_init` | 为轨迹采集构造 FIFO 初始解 |
| `_run_heuristic_lns_trace` | 启发式 LNS 仿真并记录修复/接受样本 |
| `collect_bc_data` | 跨实例收集修复行为克隆数据 |
| `train_repair_bc` | 交叉熵训练修复头 |
| `collect_accept_data` | 收集接受/拒绝样本 |
| `train_accept_bc` | 训练接受判别头 |
| `main` | 采集轨迹 → 训练 → 保存 `lns_policy_*.pt` |

### `PPO_model.py`

| 类/函数 | 作用 |
|---------|------|
| `Memory` | PPO rollout 缓存（状态、动作、奖励、图张量） |
| `MLPs` | 构解阶段工序节点多路 MLP 嵌入 |
| `HGNNScheduler` | 构解用异构图 actor-critic |
| `PPO` | PPO 更新、`policy_old` 同步 |

### `mlp.py`

| 类 | 作用 |
|----|------|
| `MLP` / `MLPActor` / `MLPCritic` | 通用 MLP 构件（L2D 风格） |

### `compare_results.py`

| 函数 | 作用 |
|------|------|
| `_mean_metrics` | 从 xlsx 前缀列求 mk/en/pen 均值 |
| `_print_metrics` | 打印指标与加权和 |
| `_baseline_column_means` | 解析 `results.xlsx` 列组均值 |
| `_hv_summary` | 汇总 init/LNS 超体积（原始空间，旧口径） |
| `_compare_prev` / `_win_rate` | 与历史 run 逐实例胜负 |
| `main` | 加载最新 `ml_lns_*.xlsx` 并对比基线 |

### `validate.py`

| 函数 | 作用 |
|------|------|
| `get_validate_env` | 构建验证集 Gym 环境 |
| `validate` | 贪心策略验证集平均目标 |

---

## `common/`

### `instance.py`

| 定义 | 作用 |
|------|------|
| `FJSPInstance` | 静态问题数据：加工时间、邻接、能耗、交期特征 |
| `resolve_add_path` | `raw` 路径映射到 `add` 路径 |
| `load_instance` | 从 raw/add 文件对加载 `FJSPInstance` |

---

## `env/`

### `fjsp_env.py`

| 定义 | 作用 |
|------|------|
| `EnvState` | 构解策略输入张量包 |
| `convert_feat_job_2_ope` | 作业特征广播到工序维 |
| `FJSPEnv` | 事件驱动 MO-FJSP 构解 Gym 环境（`step` 逐工序派工） |

### `lns_repair_env.py`

| 定义 | 作用 |
|------|------|
| `LNSGraphState` | LNS-HGNN 输入（工序/机器特征、邻接、上下文） |
| `LNSRepairState` | 部分解 + 仿真状态 |
| `LNSRepairEnv` | 从破坏后部分解逐步修复至完整调度 |

### `load_data.py`

| 函数 | 作用 |
|------|------|
| `load_fjs` | 解析 raw+add 为张量列表 |
| `nums_detec` | 统计工件数、机器数、工序数 |
| `edge_detec` / `energy_detec` | 解析单行工序–机器时间/能耗 |
| `parse_additional` | 解析 add 文件中的作业特征与运输矩阵 |

### `case_generator.py`

| 类 | 作用 |
|----|------|
| `CaseGenerator` | 随机生成训练/测试 FJSP 实例行文本 |

---

## `eval/`

### `schedule_solution.py`

| 定义 | 作用 |
|------|------|
| `ScheduleSolution` | 解编码：`machines[]` + `sequence[]` + 目标/派工序 |
| `build_solution_from_env` | 从已完成 `FJSPEnv` 提取解 |
| `build_solution_from_lns_state` | 从 `LNSRepairEnv` 状态构建解 |
| `build_fifo_solution` | **FIFO 基线**：SPT 机器 + 作业顺序序列，经快速仿真求目标 |
| `complete_machines_spt` | 未分配工序填 SPT 机器 |

### `fast_scheduler.py`

| 定义 | 作用 |
|------|------|
| `SimulationResult` | 仿真输出的开工/完工/派工序与三目标 |
| `FastScheduleEvaluator` | 列表调度仿真（LNS 内层高频评估） |

### `env_evaluator.py`

| 类 | 作用 |
|----|------|
| `EnvScheduleEvaluator` | 用 Gym 环境重放派工序，输出可信目标（最终验证） |

### `moo_metrics.py`

| 函数 | 作用 |
|------|------|
| `fast_non_dominated_sort` | 快速非支配排序 |
| `hv_2d_min` / `hv_3d_min` | 2D/3D 超体积（最小化） |
| `weighted_relative_reward` | 成对加权相对改进 `mo_r` |
| `weighted_relative_total` | 相对初始解累积得分 `mo_total` |
| `fifo_ratio_distance` | FIFO 比值空间欧氏距离（构解/LNS 选解统一规则） |
| `pick_by_fifo_ratio` | 候选集中选距离最小者 |
| `normalize_to_fifo_ratio` | 目标 ÷ FIFO 基线，得到比值坐标 |
| `hv_single` | **单点 HV**：FIFO 比值空间，参考点 `(2,2,2)`，FIFO≈1 |
| `igd_single` / `compute_igd` | 单点/前沿 IGD |
| `load_per_instance_baseline` | 从 `results.xlsx` 读 NSGA2/1508 等列 |
| `build_multi_ref_front` | 构造 {FIFO, NSGA2, 1508} 多参考前沿 |
| `ParetoArchive` | LNS 有界非支配精英档案 |

---

## `graph/`

| 类 | 作用 |
|----|------|
| `GATedge` / `MLPsim`（`hgnn.py`） | 构解 HGNN 的机器/工序消息传递 |
| `LNSHGNN`（`lns_hgnn.py`） | LNS 专用二部图编码 + 全局上下文 |

---

## `lns/`

### `lns_solver.py`

| 定义 | 作用 |
|------|------|
| `LNSConfig` | LNS 超参 dataclass（破坏、接受、DRL、重启等） |
| `LNSResult` | 最优解、精英集、迭代统计 |
| `_accept_candidate` | `mo_total_vs_init` 规则 + 可选 DRL 接受头 |
| `run_lns` | **主循环**：destroy → repair → accept → 精英/重启 → polish |

### `destroy.py`

| 函数 | 作用 |
|------|------|
| `sample_destroy_operator` | 加权随机选破坏算子 |
| `destroy_random_ops` / `destroy_random_ma` | 随机工序/机器破坏 |
| `destroy_critical_path_seq` / `destroy_critical_ma` | 关键路径破坏 |
| `destroy_high_penalty` | 高惩罚工件破坏 |
| `destroy_random_jobs_ma` | 随机工件机器重分配 |
| `apply_destroy` | 按名称调度破坏算子 |

### `repair.py`

| 函数 | 作用 |
|------|------|
| `repair_best_insertion` | 最优插入修复 |
| `repair_ma_local_search` | 机器重指派局部搜索 |
| `polish_sequence_swaps` | 序列相邻交换抛光 |
| `repair_solution_heuristic` | 启发式修复流水线 |
| `repair_solution` | 统一入口：`heuristic` / `drl` / `hybrid` |

### `drl_policies.py` / `drl_repair.py`

| 定义 | 作用 |
|------|------|
| `LNSPolicyNetwork` | 共享 LNS-HGNN + RepairHead + AcceptHead |
| `load_lns_policy` / `save_lns_policy` | 加载/保存 LNS 策略 |
| `repair_rollout` | 在 `LNSRepairEnv` 上 rollout 修复策略 |
| `repair_drl_guided` | hybrid 模式下 DRL 修复封装 |

---

## `scripts/`

| 脚本 / 函数 | 作用 |
|-------------|------|
| `run_datasets_t300_full.sh` | datasets 370 实例五组 300 s 全量 benchmark |
| `run_datasets_t300_smoke.sh` | 20 实例 smoke |
| `run_datasets_nsga_smoke.sh` | NSGA2/NSGA3 对比，20 实例 smoke |
| `run_datasets_nsga_full.sh` | NSGA2/NSGA3 全量 370 + 统一报告 |
| `run_datasets_nsga_resume.sh` | NSGA3 断点续跑、合并 xlsx、生成 9 组报告 |
| `report_unified_benchmark.py` | 生成统一 MOO 文本报告（mk/en/pen/HV/IGD） |
| `report_datasets_by_subset.py` | datasets 按子集（Barnes、Hurink_edata 等）细分表格 |
| `report_datasets_per_instance.py` | datasets 逐实例宽表（370 行 × 各方法 mk/en/pen/HV） |
| `compare_benchmark_suite.py` | 多 xlsx 对比入口 |
| `verify_t300_gates.py` | 300 s 实验验收门槛检查 |
| `analyze_benchmark_results.py` | 逐实例 head-to-head 分析 |
| `validate_lns_env.py` | 校验 `LNSRepairEnv` 与快速仿真一致性 |

---

## `utils/`

| 文件 | 作用 |
|------|------|
| `my_utils.py` | `read_json` / `write_json` |
| `create_ins.py` | 调用 `CaseGenerator` 批量写 add 文件 |
| `modelsize_estimate.py` | 统计参数量与激活显存 |
| `gpu_mem_track.py` | GPU 张量分配跟踪 |

---

## 方法配置对照

| 报告名称 | 配置要点 | `repair_mode` | `use_drl_accept` |
|----------|----------|---------------|------------------|
| DRL | `--skip_lns` | — | — |
| DRL-300s | `--skip_lns --construct_budget_sec 300` | — | — |
| DRL+LNS | `config_lns_*_safe.json` | `heuristic` | `false` |
| **DRL+LNS(DRL)** | `config_lns_*_parallel.json` | **`hybrid`** | **`true`** |
| Random+LNS | `config_lns_*_random_safe.json` | `heuristic` | `false`，`init=RANDOM` |
| **NSGA2** | `config_lns_datasets_nsga2.json` | — | —，`init=NSGA2`，pop24/gen20 |
| **NSGA3** | `config_lns_datasets_nsga3.json` | — | —，`init=NSGA3`，pop16/gen10 |

datasets 上 NSGA 与 DRL 五组同表比较（`--tag datasets`），主表含 **Baseline(FIFO)**，不算 1508 的 IGD。`Hurink_edata/orb7.fjs` 与 `Hurink_vdata/orb7.fjs` 对 NSGA 使用 FIFO 回退（与 DRL 一致）。

```bash
# NSGA smoke / full
bash scripts/run_datasets_nsga_smoke.sh
bash scripts/run_datasets_nsga_full.sh
# 断点续跑 + 9 组报告
bash scripts/run_datasets_nsga_resume.sh
```

## 指标口径

- **mk / en / pen**：测试集算术均值。
- **HV_mean**：每实例在 FIFO 比值空间 \((mk/mk_{FIFO}, en/en_{FIFO}, pen/pen_{FIFO})\) 的单点超体积，参考点 `(2,2,2)`；FIFO 自身约为 **1.0**，越大越好。
- **IGD_NSGA2**：相对 `results.xlsx` 中 NSGA2-1610 列的逐实例 IGD 均值。
- **选解**：候选集上 `fifo_ratio_distance` 最小（与 DRL 构解一致）。

## 数据路径

- **1508 主集**：`../datasets/1508/`（100 实例，15×8，全 DRL 初始解）
- **datasets 合集**：`../datasets/raw` + `../datasets/add`（370 实例，29 种规模；仅 8 个 15×8 用 DRL，其余 FIFO）
- **add 生成**：`python ../create_ins.py --raw ../datasets/raw --add ../datasets/add --seed 42`

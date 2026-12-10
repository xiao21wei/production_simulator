# NSGA-II / NSGA-III 独立运行说明

本目录复制自 `DRL-LNS-code` 中的 NSGA-II/NSGA-III 实现，并补齐了实例解析和统一命令行入口。算法、调度解码、目标函数、局部修复以及默认参数均沿用 DRL-LNS 的实现。新目录不加载 DRL 模型，也不依赖 `DRL-LNS-code` 的运行路径。

## 目录结构

```text
NSGA/
├── config_nsga.json          # DRL-LNS 原始 NSGA 默认配置
├── run.py                    # 统一命令行入口
├── nsga2.py                  # NSGA-II Python API
├── nsga3.py                  # NSGA-III Python API
├── common/                   # FJSP 实例读取
├── eval/                     # 调度解码、三目标计算和 Pareto 指标
├── lns/                      # NSGA polish 使用的局部搜索算子
├── nsga/                     # NSGA-II/III 算法主体
└── tests/test_nsga.py        # 默认参数及两种算法冒烟测试
```

算法主体位于 `nsga/nsga_solver.py`：

- `run_nsga2()`：使用快速非支配排序、拥挤距离和二元锦标赛选择边界个体。
- `run_nsga3()`：使用同一套交叉、变异框架，并用 Das-Dennis 参考点和小生境保留拆分子代前沿。

两种方法优化的目标均为最小化：

1. `makespan`：最后一个工序的完工时间。
2. `energy`：加工能耗与跨机器运输能耗。
3. `penalty`：相对于作业交期的提前/延期加权惩罚。

## 默认参数

默认值直接来自 `DRL-LNS-code/config_nsga.json`，新目录中的 `config_nsga.json` 与其保持一致。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `pop_size` | 48 | 种群规模 |
| `max_iters` | 120 | 最大迭代代数 |
| `time_limit_sec` | 60 | 进化阶段求解时间上限，秒 |
| `crossover_rate` | 0.9 | 交叉概率 |
| `mutation_rate` | 0.28 | 机器和工序顺序变异概率 |
| `weights.makespan` | 1.0 | Pareto 解集中选择最终方案的 makespan 权重 |
| `weights.energy` | 1.0 | 最终方案选择的 energy 权重 |
| `weights.penalty` | 1.0 | 最终方案选择的 penalty 权重 |
| `elite_size` | 16 | Pareto 精英保留数量 |
| `ref_partitions` | 6 | NSGA-III 每个目标轴的参考点划分数 |
| `polish` | true | 结束后执行机器替换和工序交换局部搜索 |
| `seed` | 42 | 随机种子 |

运行普通基准测试时不要添加任何参数覆盖项，程序会直接使用上述默认值。

## 使用项目 Python 环境

系统默认 `python` 可能是 Python 3.6，不支持本代码。请在项目根目录执行：

```bash
cd /home/luopw24/production_simulator
/home/luopw24/miniconda3/envs/simulator/bin/python -m NSGA.run --help
```

下文使用以下环境变量：

```bash
export PYTHON=/home/luopw24/miniconda3/envs/simulator/bin/python
```

## 调用 NSGA-II

在 Brandimarte Mk01 上使用全部默认参数：

```bash
$PYTHON -m NSGA.run \
  --method nsga2 \
  --only_rel_files fjsp.brandimarte.Mk01.m6j10c3.fjs \
  --output_dir /tmp/nsga_mk01
```

## 调用 NSGA-III

在 Brandimarte Mk01 上使用全部默认参数：

```bash
$PYTHON -m NSGA.run \
  --method nsga3 \
  --only_rel_files fjsp.brandimarte.Mk01.m6j10c3.fjs \
  --output_dir /tmp/nsga_mk01
```

默认目录为项目中的 `datasets/raw` 和 `datasets/add`。如果 raw/add 文件不在对应目录，可以明确传入：

```bash
$PYTHON -m NSGA.run \
  --method nsga2 \
  --raw_file datasets/raw/fjsp.brandimarte.Mk01.m6j10c3.fjs \
  --add_file datasets/add/fjsp.brandimarte.Mk01.m6j10c3.fjs \
  --output /tmp/nsga_mk01/nsga2_result.json
```

批量运行一个目录时，程序会递归查找 `.fjs`，并按相同的相对路径配对 add 文件：

```bash
$PYTHON -m NSGA.run \
  --method nsga3 \
  --raw_dir datasets/raw \
  --add_dir datasets/add \
  --max_instances 10 \
  --output_dir /tmp/nsga_brandimarte
```

`--only_rel_files` 可以使用相对路径，也可以使用文件名；多个实例用逗号分隔。`--max_instances 0` 表示不限制数量。

## Python API

```python
from NSGA import (
    FastScheduleEvaluator,
    NSGAConfig,
    build_fifo_solution,
    load_instance,
    run_nsga2,
    run_nsga3,
)

instance = load_instance(
    "datasets/raw/fjsp.brandimarte.Mk01.m6j10c3.fjs",
    "datasets/add/fjsp.brandimarte.Mk01.m6j10c3.fjs",
)
evaluator = FastScheduleEvaluator(instance)
initial = build_fifo_solution(instance)
config = NSGAConfig()  # 与 DRL-LNS 默认值相同

result2 = run_nsga2(instance, evaluator, config=config, init_sol=initial)
result3 = run_nsga3(instance, evaluator, config=config, init_sol=initial)
```

也可以从方法模块导入：

```python
from NSGA.nsga2 import run_nsga2
from NSGA.nsga3 import run_nsga3
```

## 修改参数

推荐复制 `config_nsga.json` 后修改副本，并通过 `--config` 指定：

```bash
$PYTHON -m NSGA.run \
  --method nsga3 \
  --config /path/to/my_config.json \
  --only_rel_files fjsp.brandimarte.Mk01.m6j10c3.fjs
```

冒烟测试或快速验证时也可使用命令行覆盖，例如：

```bash
$PYTHON -m NSGA.run \
  --method nsga2 \
  --pop_size 8 \
  --max_iters 1 \
  --time_limit_sec 5 \
  --elite_size 4
```

命令行覆盖只影响本次调用，不会修改默认配置文件。

## 输入和输出

raw 文件是标准 FJSP 数据：第一行为作业数、机器数和总工序数，之后每个作业一行，包含工序数以及每道工序的可用机器和加工时间。

add 文件依次包含：

1. 每个作业的机器加工能耗；
2. 每个作业五列特征：权重、就绪时间、交期、提前惩罚系数、延期惩罚系数；
3. 可选的运输时间矩阵和运输能耗矩阵。

输出 JSON 默认命名为 `nsga2_result.json` 或 `nsga3_result.json`，其中包含：

- `objectives`：最终 makespan、energy、penalty；
- `initial_objectives`：FIFO 初始解目标；
- `runtime_seconds`：算法主体耗时；
- `process_runtime_seconds`：实例读取、初始化、算法和 polish 的总耗时；
- `iterations`、`pareto_size`、`hypervolume`；
- `schedule`：每道工序的作业号、工序号、机器号、开始时间、结束时间和加工时间；
- `config`：本次运行实际使用的完整配置。

`time_limit_sec` 只限制主进化循环。初始种群构造以及结束后的 `polish` 不在该计时窗口内，因此总耗时可能略高于配置值。

## 测试

默认参数一致性测试以及 NSGA-II/III 完整调度调用测试：

```bash
cd /home/luopw24/production_simulator
$PYTHON -m unittest discover -s NSGA/tests -v
```

测试使用小种群和 1 代完成快速冒烟验证；默认参数已经由单独测试与 `config_nsga.json` 逐项核对。正式效果测试应使用上面的默认参数命令。

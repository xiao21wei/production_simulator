# 超体积（HV）计算说明

> 适用范围：当前 `production_simulator` 的模型测试与多目标求解结果包装层。
> 代码依据：`simulator/reoptimization.py`、`simulator/objective_metrics.py`、
> `DRL-LNS-code/eval/moo_metrics.py`、`DRL-LNS-code/NCO/inference.py`。
> 更新日期：2026-12-16

## 1. 当前口径结论

当前 Web 模型测试中显示的 `hypervolume` 字段，使用
`hv_single_norm01` 口径，由每个方法最终调度方案的三个优化目标计算得到：

- Makespan（最大完工时间）。
- 总能耗。
- 交付成本（提前/延期惩罚）。

三个目标均为**越小越好**。系统以同一实例的 FIFO+SPT 结果为基准，将三个目标
分别归一化为比率，再在参考点 `(2, 2, 2)` 下计算单点三维超体积，最后线性映射
到 `[0, 1]`：

```text
HV = 0  -> 与 FIFO+SPT 基准相当、综合劣于 FIFO，或未进入参考点覆盖区
HV = 1  -> 三个目标同时达到理想值 (0, 0, 0)
HV 越大  -> 三个目标的综合表现越好
```

当前 Web 的方法级 HV 是**单个代表解的目标向量**对应的单点超体积，不是多个
Pareto 解组成解集的并集体积。即使求解器返回了 Pareto 前沿，方法级
`hypervolume` 仍由该方法的代表解 `objectives` 与 `fifo_objectives` 计算；
Pareto 前沿只作为附加明细保存。

## 2. 三个优化目标

### 2.1 目标向量

每个完整可行调度对应一个三目标向量：

$$
\mathbf f
=
\left(
f_M,\ f_E,\ f_P
\right)
=
\left(
\text{Makespan},\
\text{总能耗},\
\text{交付成本}
\right)
$$

| 目标 | 字段 | 优化方向 | 含义 |
| --- | --- | --- | --- |
| 最大完工时间 | `makespan` | 最小化 | 所有 Job 完成最后一道工序时的最大完成时刻 |
| 总能耗 | `energy` | 最小化 | 调度方案的加工能耗与跨机运输能耗之和 |
| 交付成本 | `penalty` | 最小化 | 所有 Job 的提前完成和延期完成惩罚之和 |

系统在统一计算 HV 前会把字段别名统一映射为上述三个标准字段：

- `energy` 兼容 `total_energy`、`energy_consumption`。
- `penalty` 兼容 `delivery_cost`、`earliness_tardiness_cost`。

### 2.2 模型测试评估器中的定义

模型测试评估器按以下方式生成目标值。

Makespan：

$$
f_M
=
\max_{j \in J} C_j
=
\max_{o \in O} \text{end}_o
$$

其中 $C_j$ 是 Job 最后一道工序的完成时间，$\text{end}_o$ 是工序 $o$ 的结束时间。

总能耗：

$$
f_E
=
\sum_{j \in J}
\left(
\sum_{o \in j} e_{o,m(o)}
+
\sum_{\text{相邻工序换机}} e^{\mathrm{trans}}_{m_{\mathrm{prev}},m_{\mathrm{next}}}
\right)
$$

其中 $e_{o,m(o)}$ 是工序 $o$ 在所选机器上的加工能耗，
$e^{\mathrm{trans}}$ 是相邻工序切换机器时的运输能耗。HV 计算本身不重新计算
能耗，而是直接消费求解结果中已经给出的 `energy`。

交付成本：

$$
f_P
=
\sum_{j \in J}
w_j
\left[
c_j^{\mathrm{early}}\max(0,d_j-C_j)
+
c_j^{\mathrm{tardy}}\max(0,C_j-d_j)
\right]
$$

其中：

- $w_j$：Job 权重，来自交付数据的 `priority`。
- $d_j$：Job 交期，来自 `due_time`。
- $c_j^{\mathrm{early}}$：提前完成单位成本，来自 `earliness_cost`。
- $c_j^{\mathrm{tardy}}$：延期完成单位成本，来自 `tardiness_cost`。
- $C_j$：Job 完成时间。

当前多目标模型测试（LNS、NCO、NSGA2、NSGA3）的交付参数取自
`delivery_cost1/`。三个目标必须来自同一套完整、可行的调度方案，不能从
不同方法分别挑选单项最优值拼接成一个目标向量。

## 3. FIFO+SPT 基准与归一化

### 3.1 FIFO+SPT 基准向量

对每个实例，先计算同一 `raw`、`add` 和 `delivery_cost1` 数据上的
FIFO+SPT 三目标：

$$
\mathbf f^{\mathrm{FIFO}}
=
\left(
f_M^{\mathrm{FIFO}},\
f_E^{\mathrm{FIFO}},\
f_P^{\mathrm{FIFO}}
\right)
$$

这个向量是当前实例所有参与比较方法共用的基准。它不取所有方法的最大值、
最小值或平均指标，而是该实例自身的 FIFO+SPT 调度结果。

### 3.2 比率归一化

任意候选解的三目标比率定义为：

$$
r_M
=
\frac{f_M}{f_M^{\mathrm{FIFO}}+10^{-9}},
\qquad
r_E
=
\frac{f_E}{f_E^{\mathrm{FIFO}}+10^{-9}},
\qquad
r_P
=
\frac{f_P}{f_P^{\mathrm{FIFO}}+10^{-9}}
$$

代码实现为：

```python
ratio = (
    makespan / (fifo_makespan + 1e-9),
    energy / (fifo_energy + 1e-9),
    penalty / (fifo_penalty + 1e-9),
)
```

分母加入 `1e-9` 用于避免零除。FIFO+SPT 自身在三个坐标上的比率约为
`(1, 1, 1)`；某个目标优于 FIFO 时对应比率小于 `1`，劣于 FIFO 时大于 `1`。

## 4. 参考点与超体积计算

### 4.1 参考点

当前系统固定使用参考点：

$$
\mathbf R
=
\left(
r_{\mathrm{ref}},\
r_{\mathrm{ref}},\
r_{\mathrm{ref}}
\right)
=
(2,\ 2,\ 2)
$$

对应代码常量：

```python
HYPERVOLUME_REFERENCE_RATIO = 2.0
```

因此，本系统 HV 的参考点是**同一实例 FIFO+SPT 目标的 2 倍**，不会根据其他
方法的最优值动态变化。

### 4.2 单点计算

对于单个候选解的归一化向量
$\mathbf r=(r_M,r_E,r_P)$，它相对参考点构成的超矩形体积为：

$$
\mathrm{HV}_{\mathrm{raw}}(\mathbf r)
=
\begin{cases}
(2-r_M)(2-r_E)(2-r_P), & r_M<2,\ r_E<2,\ r_P<2 \\[4pt]
0, & \text{其他情况}
\end{cases}
$$

点恰好落在参考点上或超出参考点任一坐标时，该点不贡献体积，结果为 `0`。
例如，FIFO+SPT 的比率为 `(1, 1, 1)`，原始超体积为：

$$
\mathrm{HV}_{\mathrm{raw}}(\text{FIFO})
=
(2-1)\times(2-1)\times(2-1)
=
1
$$

理想点 `(0, 0, 0)` 的原始超体积为：

$$
\mathrm{HV}_{\mathrm{raw}}(\text{理想点})
=
(2-0)\times(2-0)\times(2-0)
=
8
$$

### 4.3 映射到 `[0, 1]`

为了将 FIFO+SPT 设为 `0`、理想点设为 `1`，系统使用：

$$
\mathrm{HV}_{\mathrm{norm01}}
=
\operatorname{clip}
\left(
\frac{\mathrm{HV}_{\mathrm{raw}}-1}{2^3-1},
\ 0,\ 1
\right)
=
\operatorname{clip}
\left(
\frac{\mathrm{HV}_{\mathrm{raw}}-1}{7},
\ 0,\ 1
\right)
$$

其中分母：

$$
2^3-1=7
$$

是参考体积 `8` 与 FIFO 基准体积 `1` 的差值。

最终结果：

```text
FIFO 基准                   -> 0
三个目标同时达到理想值      -> 1
其余可行解                  -> 映射到 [0, 1] 之间
```

### 4.4 通用三维集合算法

底层 `hv_3d_min(points, reference)` 不只支持单点，也支持多个目标点（分析中
通常传入非支配前沿）。其计算步骤为：

1. 过滤掉任一目标不小于参考点的点。
2. 取出所有不同的 $z$ 坐标并按从小到大排序，形成相邻的
   `[z_low, z_high]` 三维切片。
3. 在每个切片 `[z_low, z_high]` 中，筛选 $z \le z_{\mathrm{low}}$ 的点，
   将其投影到二维平面。
4. 计算投影点在参考点之前的二维并集面积。
5. 将二维面积乘以切片厚度并累加。

当输入只有一个点时，该算法等价于三维矩形体积乘积公式：

$$
\mathrm{HV}_{\mathrm{raw}}
=
\prod_{i\in\{M,E,P\}}(2-r_i)
$$

## 5. 计算示例

以下示例使用同一个实例的 FIFO+SPT 基准：

```text
FIFO+SPT = (100, 200, 50)
```

为便于展示，表中省略分母 `1e-9` 的微小影响，并保留 6 位小数。

| 候选方案 `(f_M, f_E, f_P)` | 比率 `(r_M, r_E, r_P)` | 原始 HV | `[0,1]` 归一化 HV | 说明 |
| --- | --- | ---: | ---: | --- |
| `(100, 200, 50)` | `(1, 1, 1)` | `1.000000` | `0.000000` | 与 FIFO 完全相同 |
| `(50, 100, 25)` | `(0.5, 0.5, 0.5)` | `3.375000` | `0.339286` | 三个目标同时改善 50% |
| `(80, 220, 40)` | `(0.8, 1.1, 0.8)` | `1.296000` | `0.042286` | 能耗略差，但综合仍优于 FIFO |
| `(200, 100, 25)` | `(2.0, 0.5, 0.5)` | `0.000000` | `0.000000` | Makespan 达到参考边界，该点不贡献体积 |

第二个例子的完整计算为：

$$
\mathrm{HV}_{\mathrm{raw}}
=
(2-0.5)^3
=
3.375
$$

$$
\mathrm{HV}_{\mathrm{norm01}}
=
\frac{3.375-1}{7}
=
0.339285714\ldots
$$

该值与 `tests/test_web_app.py` 中的
`test_hypervolume_uses_shared_fifo_normalized_reference` 一致。

## 6. 当前代码调用链

当前模型测试结果从求解器返回到 Web 显示时，HV 会经过以下计算链：

```mermaid
flowchart LR
    A[求解器返回调度结果] --> B[objectives 三目标]
    C[同实例 FIFO+SPT 基准] --> D[fifo_objectives]
    B --> E[ensure_hypervolume]
    D --> E
    E --> F[compute_hypervolume]
    F --> G[drl_hv_single_norm01]
    G --> H[hv_single_norm01]
    H --> I[normalize_to_fifo_ratio]
    I --> J[hv_3d_min / hv_2d_min]
    J --> K[hypervolume 字段与元数据]
```

主要实现位置：

| 处理步骤 | 代码位置 |
| --- | --- |
| 统一读取三目标与 FIFO 基准，挂接 HV | `simulator/reoptimization.py`：`compute_hypervolume()`、`ensure_hypervolume()` |
| 动态加载 DRL-LNS 指标实现 | `simulator/objective_metrics.py`：`drl_hv_single_norm01()` |
| 比率归一化与单点原始 HV | `DRL-LNS-code/eval/moo_metrics.py`：`normalize_to_fifo_ratio()`、`hv_single()` |
| `[0,1]` 归一化 | `DRL-LNS-code/eval/moo_metrics.py`：`hv_single_norm01()` |
| 三维/二维体积计算 | `DRL-LNS-code/eval/moo_metrics.py`：`hv_3d_min()`、`hv_2d_min()` |
| NSGA 运行使用的同类公式 | `DRL-LNS/eval/moo_metrics.py` |
| NCO 内部原始 HV | `DRL-LNS-code/NCO/inference.py`：`_hv_single()` |

`ensure_hypervolume()` 只要同时获得有效的 `objectives` 和 `fifo_objectives`，就会
根据三目标重新计算 HV，并覆盖求解器原先返回的 HV 字段。当前结果会附带以下
元数据：

```json
{
  "hypervolume": 0.339285714291,
  "hypervolume_method": "hv_single_norm01",
  "hypervolume_normalization": "fifo_spt_ratio",
  "hypervolume_reference": "fifo_spt",
  "hypervolume_reference_ratio": 2.0
}
```

## 7. 各方法内部的 HV 与最终显示 HV

不同方法内部可能使用不同的候选解选择策略；但进入当前模型测试对比结果前，
最终统一使用 `hv_single_norm01` 公式重新计算。单结果包装由
`ensure_hypervolume()` 完成，批量汇总由 `_entry_hv_single_norm01()` 再次按
相同口径计算。

| 方法 | 内部选择方式（当前实现） | 当前结果中的 `hypervolume` |
| --- | --- | --- |
| LNS | 默认配置下可在搜索接受和候选选择中使用 FIFO 比率空间原始 `hv_single` | 由代表解三目标重新计算 `hv_single_norm01` |
| NCO | 内部候选按 FIFO 比率距离选择，并计算原始 `selected_hypervolume` | 包装层根据最终三目标重新计算 `hv_single_norm01`，覆盖原始值 |
| NSGA2 / NSGA3 | 使用自身 Pareto 与非支配排序流程选择代表解 | 包装层根据最终三目标计算 `hv_single_norm01` |
| FIFO+SPT 基线 | 以 FIFO+SPT 调度结果作为三目标 | 三目标与基准相同，归一化 HV 为 `0` |
| DRL 基线 | 使用 DRL 构造调度结果 | 包装层根据最终三目标计算 `hv_single_norm01` |
| HLS / IAC | 当前 HLS 为单目标 Makespan；IAC 为构造方法对比 | 不使用本三目标 HV |

当前 LNS 模型测试页使用 LNS、NCO、NSGA2、NSGA3 四种方法。每种方法在当前
实例上运行一次；`LNS_MODEL_TEST_RUNS = 1`。当未来存在多次运行结果时，批量
汇总会选取 `hypervolume` 最高的一次作为代表运行，但方法级 `hypervolume`
仍是代表解的单点 HV，而不是多个运行结果组成前沿的并集体积。

结果中的 `hypervolume_method_front` 记录该方法可用返回候选中的非支配目标点
集合；它不等于当前 `hypervolume` 字段计算时使用的三维解集并集体积。当前页面
展示的 `hypervolume` 仍应按第 4 节的单点公式理解。

## 8. 跨实例统计

由于每个实例的结果都先按 FIFO+SPT 比率归一化并映射到 `[0,1]`，同一个实例内
不同方法的 HV 可以直接比较；不同实例间通常使用等权平均：

$$
\overline{\mathrm{HV}}
=
\frac{1}{N}
\sum_{i=1}^{N}\mathrm{HV}_i
$$

当前页面在显示时通常保留 4 位小数。历史结果保存在
`log/model_test/history/lns/lns_history.csv` 的 `hypervolume` 列中。

需要注意，归一化 HV 是综合评分，不是物理体积，也不是单个目标的百分比改进。
它不能替代对 Makespan、总能耗和交付成本原始值的查看。

## 9. 边界情况与使用限制

1. **任一目标达到或超过 FIFO 的 2 倍，HV 归零。**
   例如 Makespan 比率恰好为 `2.0` 时，点位于参考点边界，不计入体积。

2. **原始 HV 小于 1 的结果会被截断为 0。**
   例如候选解综合表现差于 FIFO 时，按
   $\operatorname{clip}((\mathrm{HV}_{\mathrm{raw}}-1)/7,0,1)$ 得到的归一化结果为
   `0`，因此多个“差于 FIFO”的解可能失去区分度。

3. **HV 不替代可行性检查。**
   目标向量必须来自可行调度；不可行或缺少完整工序的方案不能通过 HV 获利。
   可行性仍需检查 `feasible`、工序完整性、机器冲突和 Job 顺序约束。

4. **HV 不包含权重。**
   三个目标在几何空间中使用相同的参考比率 `2.0`，HV 本身没有
   `weights` 参数。LNS/NSGA 配置中的权重用于其内部接受或入选策略，不参与
   本 HV 公式。

5. **不能混用不同参考比率或不同 FIFO 基准。**
   改变 `reference_ratio`、FIFO 基准、数据集或 `delivery_cost` 文件后，
   HV 数值不再与当前口径直接可比。

6. **缺少非有限目标时不能计算标准 HV。**
   目标必须是有限数值。单结果包装 `ensure_hypervolume()` 在无法从
   `objectives` 与 `fifo_objectives` 复算时，才会保留求解器已有的有限 HV；
   批量模型测试汇总 `_finalize_lns_batch_results()` 要求能够复算，否则将对应
   运行判为失败。正常模型测试会优先按统一公式重新计算。

7. **当前页面 HV 不是 `evaluate_common_hypervolumes()` 的公共前沿口径。**
   `simulator/objective_metrics.py` 还提供
   `evaluate_common_hypervolumes()`、`hypervolume_3d()` 和按所有可行点最大目标
   值归一化的离线分析函数。这些函数用于多轮/公共前沿分析，不是当前 Web
   模型测试方法级 `hypervolume` 字段的默认计算路径。

## 10. 快速核对公式

在给定实例上，把某方法最终结果的三个目标和该实例 FIFO+SPT 的三个目标代入
以下公式即可复算当前页面 HV：

```text
输入：
    fM, fE, fP                 # 方法最终调度方案的三目标
    fifoM, fifoE, fifoP       # 同实例 FIFO+SPT 三目标

计算：
    rM = fM / (fifoM + 1e-9)
    rE = fE / (fifoE + 1e-9)
    rP = fP / (fifoP + 1e-9)

    if rM >= 2 or rE >= 2 or rP >= 2:
        raw = 0
    else:
        raw = (2 - rM) * (2 - rE) * (2 - rP)

    hv = clamp((raw - 1) / 7, 0, 1)
```

## 11. 相关文件

- [simulator/reoptimization.py](../simulator/reoptimization.py)
- [simulator/objective_metrics.py](../simulator/objective_metrics.py)
- [DRL-LNS-code/eval/moo_metrics.py](../DRL-LNS-code/eval/moo_metrics.py)
- [DRL-LNS/eval/moo_metrics.py](../DRL-LNS/eval/moo_metrics.py)
- [DRL-LNS-code/NCO/inference.py](../DRL-LNS-code/NCO/inference.py)
- [DRL-LNS-code/run_ml_lns.py](../DRL-LNS-code/run_ml_lns.py)
- [tests/test_web_app.py](../tests/test_web_app.py)
- [tests/test_objective_metrics.py](../tests/test_objective_metrics.py)
- [log/model_test/history/lns/lns_history.csv](../log/model_test/history/lns/lns_history.csv)

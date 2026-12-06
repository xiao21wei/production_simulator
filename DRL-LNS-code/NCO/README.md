# NCO 多目标 FJSP 模型调用包

本目录是一个可独立上传、部署的模型调用包，封装了论文
**Neural Multi-Objective Combinatorial Optimization for Flexible Job Shop Scheduling Problems**
中的多目标 FJSP 方法，供其他系统通过命令行或 HTTP 接口调用。

## 方法说明

- 模型架构：`mo_daniel_conditional_op_and_mch`，即 **DCAN**
  （preference-conditional dual attention network）。
- 训练规模：`SD1`，`10 jobs × 5 machines`。
- 优化目标：
  - `makespan`
  - `earliness_tardiness_cost`
  - `energy_consumption`
- 求解方式：为实例生成一组偏好向量，采样偏好条件策略得到多个调度方案，
  再返回非支配 Pareto 前沿，并基于“相对 FIFO 比值距离最小”给出推荐解。
- 模型权重：`models/10x5_mo_daniel_conditional_op_and_mch_mak_ear_tar_cos_ene_con_MO.pth`

## 目录结构

```text
NCO/
├── app.py                 # Flask HTTP 服务
├── inference.py           # 核心模型推理与单实例求解 API
├── requirements.txt
├── README.md
├── models/                # 模型 checkpoint
├── data/sample/           # 示例 FJSP 实例
└── nco_lib/               # 模型、环境、工具代码的独立打包副本
```

## 环境准备

```bash
cd NCO
python -m pip install -r requirements.txt
```

如需使用 GPU：

```bash
export NCO_DEVICE=cuda
```

仅使用 CPU：

```bash
export NCO_DEVICE=cpu
```

## 方式一：命令行调用

```bash
python inference.py data/sample/BrandimarteMk1.fjs \
  --add-data data/sample/BrandimarteMk1.add.fjs \
  --device cuda \
  --num-candidates 105 \
  --seed 50
```

输出为 JSON，主要字段如下：

```json
{
  "objectives": ["makespan", "earliness_tardiness_cost", "energy_consumption"],
  "fifo_baseline": {
    "makespan": 42.0,
    "earliness_tardiness_cost": 1505.0,
    "energy_consumption": 551.0
  },
  "pareto_front": [
    {
      "makespan": 46.0,
      "earliness_tardiness_cost": 1299.0,
      "energy_consumption": 593.0
    }
  ],
  "selected_solution": {
    "makespan": 46.0,
    "earliness_tardiness_cost": 1299.0,
    "energy_consumption": 593.0
  },
  "selected_hypervolume": 0.95
}
```

## 方式二：HTTP 服务

启动服务：

```bash
export NCO_DEVICE=cuda
export NCO_PORT=8000
python app.py
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

调用求解接口：

```bash
curl -X POST http://127.0.0.1:8000/solve \
  -H "Content-Type: application/json" \
  -d '{
        "instance_text": "10 6 3.0\n...",
        "add_data_text": "10 6 3.0\n...",
        "num_candidates": 105,
        "seed": 50
      }'
```

接口说明：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `instance_text` | string | 是 | 标准 FJSP 文本实例内容 |
| `add_data_text` | string | 否 | 多目标附加数据，包含能耗、权重、交货期、运输时间/能耗等 |
| `num_candidates` | int | 否 | 偏好候选数量，默认 `105` |
| `seed` | int | 否 | 随机种子，默认 `50` |

## 输入数据格式

### FJSP 实例文本

与 Brandimarte 标准格式一致，第一行为：

```text
<工件数> <机器数> <平均可选机器数>
```

后续每行描述一个工件：

```text
<工序数> <第1道工序可选机器数> <机器号> <加工时间> ...
```

### 附加数据文本

如果需要精确复现论文中的能耗、成本和交货期指标，应同时提供 `add_data_text`。
格式与项目 `data/add/Brandimarte/*.fjs` 相同，包含：

- 每道工序的加工能耗
- 每个工件的权重、就绪时间、交货期、提前/拖期成本
- 机器间运输时间矩阵
- 机器间运输能耗矩阵

如果不提供 `add_data_text`，环境会随机生成上述参数；因此结果可复现性依赖于 `seed`，
并且只能作为“普通 FJSP + 随机多目标参数”的调用方式。

## Python 直接调用

```python
from pathlib import Path
from inference import NCOSolver

instance_text = Path("data/sample/BrandimarteMk1.fjs").read_text(encoding="utf-8")
add_data_text = Path("data/sample/BrandimarteMk1.add.fjs").read_text(encoding="utf-8")

solver = NCOSolver(device="cuda", num_candidates=105, seed=50)
result = solver.solve(instance_text, add_data_text=add_data_text, seed=50)
print(result["selected_solution"])
```

## 部署建议

1. 将整个 `NCO/` 目录上传到服务器。
2. 安装 `requirements.txt`。
3. 把模型文件保留在 `models/` 下，或通过 `NCO_MODEL_PATH` 指定绝对路径。
4. 通过 `NCO_DEVICE` 选择 `cpu` 或 `cuda`。
5. 生产环境建议使用 `gunicorn` 等 WSGI 服务器运行 `app:app`。

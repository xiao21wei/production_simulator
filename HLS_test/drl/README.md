# DRL 单目标 FJSP 模型调用包

本目录是对 `/home/luopw24/fjsp-drl` 中单目标柔性作业车间调度 DRL 方法的独立部署封装。

## 方法说明

- 原方法：Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning。
- 求解目标：**makespan**（单目标）。
- 核心模型：异构图神经网络 `HGNN` + PPO。
  - 机器节点使用 `GATedge` 编码。
  - 工序节点使用多个 MLP 聚合机器、前序工序、后序工序和自身信息。
  - Actor 输出当前可行“工序—机器”动作概率，Critic 估计状态价值。
- 模型权重：`models/save_10_5.pt`。

## 目录结构

```text
drl/
├── app.py                 # Flask HTTP 服务
├── inference.py           # 模型推理与单实例求解 API
├── config.json
├── requirements.txt
├── README.md
├── models/                # 模型 checkpoint
├── data/sample/           # 示例 FJSP 实例
└── lib/                   # 独立打包的环境、模型和工具代码
```

## 环境准备

```bash
cd drl
python -m pip install -r requirements.txt
```

GPU：

```bash
export DRL_DEVICE=cuda
```

CPU：

```bash
export DRL_DEVICE=cpu
```

## 方式一：命令行调用

```bash
python inference.py data/sample/10j_5m_001.fjs \
  --device cuda \
  --num-samples 100
```

默认使用 DRL-S 采样模式。若需要贪心模式，使用：

```bash
python inference.py data/sample/10j_5m_001.fjs --greedy
```

输出示例：

```json
{
  "objective": "makespan",
  "makespan": 12.0,
  "sampling": true,
  "num_samples": 100,
  "best_batch_index": 0,
  "feasible": true,
  "schedule": [
    {
      "operation": 0,
      "job": 0,
      "operation_in_job": 0,
      "machine": 0,
      "start": 0.0,
      "end": 12.0
    }
  ]
}
```

## 方式二：HTTP 服务

启动：

```bash
export DRL_DEVICE=cuda
export DRL_PORT=8001
python app.py
```

健康检查：

```bash
curl http://127.0.0.1:8001/health
```

调用：

```bash
curl -X POST http://127.0.0.1:8001/solve \
  -H "Content-Type: application/json" \
  -d '{
        "instance_text": "10 5 3.29\n...",
        "sample": true
      }'
```

接口字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `instance_text` | string | 是 | 标准 FJSP 文本实例 |
| `sample` | bool | 否 | `true` 使用 DRL-S 采样，`false` 使用 DRL-G 贪心 |

## 输入格式

输入为 Brandimarte / fjsp-drl 使用的 FJSP 文本格式。第一行：

```text
<工件数> <机器数> <平均可选机器数>
```

后续每个工件一行：

```text
<工序数> <第1道工序可选机器数> <机器号> <加工时间> ...
```

## Python 直接调用

```python
from pathlib import Path
from inference import DRLSolver

text = Path("data/sample/10j_5m_001.fjs").read_text(encoding="utf-8")
solver = DRLSolver(device="cuda", sample=True, num_samples=100)
result = solver.solve(text)
print(result["makespan"])
```

## 部署建议

1. 将整个 `drl/` 目录上传到服务器。
2. 安装 `requirements.txt`。
3. 使用 `DRL_DEVICE` 选择 `cpu` 或 `cuda`。
4. 生产环境建议用 `gunicorn` 运行 `app:app`。

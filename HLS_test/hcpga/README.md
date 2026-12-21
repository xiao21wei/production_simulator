# HCPGA 单目标 FJSP 调用包

本目录封装了 `hcpga-main` 中的 HCPGA 方法，可作为独立服务部署，供其他系统调用求解单目标 FJSP。

## 方法说明

- 方法名：`HCPGA`
- 全称：Hybrid Constraint Programming with Genetic Algorithm
- 求解目标：`makespan`
- 核心思想：
  1. 使用 OR-Tools CP-SAT 求解 FJSP，得到可行解。
  2. 将 CP-SAT 得到的解编码为 GA 染色体，作为初始种群。
  3. 用遗传算法继续优化 makespan。

## 确定性运行

HCPGA 模型测试使用固定随机种子和固定工作量限制，不按实际运行时间停止：

- CP-SAT 固定为单 worker，关闭随机搜索，并使用固定数量的确定性时间单位。
- 60 秒参考配置使用 `1.0` 个 CP-SAT 确定性时间单位。
- GA 使用固定代数终止，60 秒参考配置使用 `200` 代。
- CP-SAT 候选解和 GA 同 Makespan 方案均按稳定调度签名排序。
- 相同实例、种子、版本和配置下，Makespan 与完整机器分配/开始时间应保持一致。

`time_budget` 现在用于换算确定性的 CP-SAT 和 GA 工作量，不等同于严格的墙钟超时。

## 目录结构

```text
hcpga/
├── app.py                # Flask HTTP 服务
├── inference.py          # HCPGA 调用封装和 CLI
├── requirements.txt
├── README.md
├── code/                 # HCPGA 核心代码
└── data/sample/          # 示例 FJSP 实例
```

## 环境准备

```bash
cd hcpga
python -m pip install -r requirements.txt
```

## 方式一：命令行调用

```bash
python inference.py data/sample/sample.fjs \
  --seed 42 \
  --time-budget 60 \
  --split 0.3
```

输出示例：

```json
{
  "objective": "makespan",
  "solved": true,
  "makespan": 12,
  "cp_sat_makespan": 12,
  "total_time_seconds": 0.1,
  "memory_bytes": 1024,
  "num_jobs": 2,
  "num_machines": 2,
  "schedule": [
    {
      "machine": 0,
      "job": 0,
      "operation_in_job": 0,
      "start": 0,
      "duration": 10,
      "end": 10
    }
  ]
}
```

## 方式二：HTTP 服务

启动：

```bash
export HCPGA_PORT=8003
python app.py
```

健康检查：

```bash
curl http://127.0.0.1:8003/health
```

调用：

```bash
curl -X POST http://127.0.0.1:8003/solve \
  -H "Content-Type: application/json" \
  -d '{
        "instance_text": "2 2 1\n2 1 1 10 1 2 2\n1 1 2 3",
        "seed": 42,
        "time_budget": 60,
        "split": 0.3
      }'
```

接口字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `instance_text` | string | 是 | 标准 FJSP 文本实例 |
| `seed` | int | 否 | 随机种子 |
| `time_budget` | float | 否 | 参考求解时间，用于换算确定性的 CP-SAT/GA 工作量 |
| `split` | float | 否 | 兼容字段；确定性模式不再按该比例分配墙钟时间 |
| `ga_args` | dict | 否 | GA 超参数，不传则使用默认值 |

## 输入格式

输入为标准 FJSP 文本格式，第一行：

```text
<工件数> <机器数> <平均可选机器数>
```

后续每个工件一行：

```text
<工序数> <第1道工序可选机器数> <机器号> <加工时间> ...
```

机器编号按 1-based 输入，内部按 0-based 处理，输出 JSON 中 `machine` 为 0-based。

## Python 直接调用

```python
from pathlib import Path
from inference import HCPGASolver

text = Path("data/sample/sample.fjs").read_text(encoding="utf-8")
solver = HCPGASolver(time_budget=60, split=0.3)
result = solver.solve(text, seed=42)
print(result["makespan"])
```

## 部署建议

1. 将整个 `hcpga/` 目录上传到服务器。
2. 安装 `requirements.txt`。
3. 通过环境变量或请求参数控制时间预算、随机种子和 GA 超参数。
4. 生产环境建议使用 `gunicorn app:app`。

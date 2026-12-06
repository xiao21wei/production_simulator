# 规则调度调用包

本目录封装了 `HLS/Experiment.cpp` 中的 6 种 FJSP 优先分派规则，可作为独立服务部署，供其他系统调用求解单目标 FJSP。

## 支持的规则

| 规则名 | 工件排序规则 | 机器选择规则 |
| --- | --- | --- |
| `FIFO_EET` | FIFO，最早可调度工件 | EET，最早结束时间 |
| `FIFO_SPT` | FIFO | SPT，最短加工时间 |
| `MOPNR_EET` | MOPNR，剩余工序数最多 | EET |
| `MOPNR_SPT` | MOPNR | SPT |
| `MWKR_EET` | MWKR，剩余工作量最大 | EET |
| `MWKR_SPT` | MWKR | SPT |

优化目标为 **makespan**。

## 目录结构

```text
rule/
├── app.py                # Flask HTTP 服务
├── rule_solver.py        # 规则求解核心代码和 CLI
├── requirements.txt
├── README.md
└── data/sample/          # 示例 FJSP 实例
```

## 环境准备

```bash
cd rule
python -m pip install -r requirements.txt
```

## 方式一：命令行调用

运行单个规则：

```bash
python rule_solver.py data/sample/sample.fjs --rule FIFO_EET
```

运行全部 6 个规则：

```bash
python rule_solver.py data/sample/sample.fjs
```

输出示例：

```json
{
  "rule": "FIFO_EET",
  "objective": "makespan",
  "makespan": 13,
  "num_jobs": 2,
  "num_machines": 2,
  "num_operations": 3,
  "schedule": [
    {
      "operation": 0,
      "job": 0,
      "operation_in_job": 0,
      "machine": 0,
      "start": 0,
      "end": 10
    }
  ]
}
```

## 方式二：HTTP 服务

启动：

```bash
export RULE_PORT=8002
python app.py
```

健康检查：

```bash
curl http://127.0.0.1:8002/health
```

调用单个规则：

```bash
curl -X POST http://127.0.0.1:8002/solve \
  -H "Content-Type: application/json" \
  -d '{
        "instance_text": "2 2 1\n2 1 1 10 1 2 2\n1 1 2 3",
        "rule": "MWKR_SPT"
      }'
```

不传 `rule` 时，会一次返回 6 个规则的结果：

```bash
curl -X POST http://127.0.0.1:8002/solve \
  -H "Content-Type: application/json" \
  -d '{
        "instance_text": "2 2 1\n2 1 1 10 1 2 2\n1 1 2 3"
      }'
```

## 输入格式

输入为标准 FJSP 文本格式：

```text
<工件数> <机器数> <平均可选机器数>
<工件1工序数> <第1道工序可选机器数> <机器号> <加工时间> ...
<工件2工序数> ...
```

机器编号按 1-based 输入，内部转换为 0-based；输出 JSON 中的 `machine` 为 0-based。

## Python 直接调用

```python
from rule_solver import solve

text = "2 2 1\n2 1 1 10 1 2 2\n1 1 2 3"
result = solve(text, "MWKR_SPT")
print(result["makespan"])
```

## 部署建议

1. 将整个 `rule/` 目录上传到服务器。
2. 安装 `requirements.txt`。
3. 使用 `gunicorn app:app` 运行 HTTP 服务。

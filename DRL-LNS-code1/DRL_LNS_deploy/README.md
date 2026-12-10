# DRL-LNS TGAgent 部署包

本目录按照《TGAgent 模型部署教程》，并参考 `HLS/HLS_test` 与
`DRL_MOFJSP/mofjsp` 的封装方式整理，提供可在 TGAgent 上上传和调用的
BentoML 服务、输入/输出 Schema、测试输入，以及 DRL-LNS 推理所需的
PyTorch 权重和最小运行时代码。

## 模型描述

`DRL-LNS` 是一个面向柔性作业车间调度问题的「深度强化学习构造 + 大邻域搜索
优化」组合模型。模型先用训练好的异构图神经网络与 PPO 策略，从实例的工序、
机器、加工时间、加工能耗和交付信息出发，逐步为每道工序选择加工机器并生成
可行的初始调度；随后用大邻域搜索在初始解上反复进行破坏和修复，进一步降低
最大完工时间、加工与运输能耗以及提前/延期交付惩罚三个目标。模型以 PyTorch
权重形式部署，推理时在 CPU 上运行，并返回完整调度方案。

## 模型介绍

`DRL-LNS` 的构造阶段使用基于边注意力的异构图神经网络对工序节点和机器节点
编码，再由 PPO Actor 在合法动作掩码约束下逐步采样工序-机器组合，得到满足
机器不重叠和作业先后顺序约束的初始调度。优化阶段使用大邻域搜索，从随机
破坏、关键路径破坏、高惩罚作业破坏等算子中选择一个破坏当前解，再用启发式
修复或 DRL 修复重新补全调度，并通过多目标相对改进规则和 DRL 接受器决定是否
接受候选解。最终服务在多个 DRL 初始解样本中选择对 FIFO 基准相对距离最小的
候选，并返回其 LNS 优化结果。

## 模型文件

- `model/save_best_15_8_110.pt`：DRL 初始解构造阶段的 HGNN-PPO 权重。
- `model/lns_policy_15_8.pt`：LNS 阶段的修复与接受策略权重。

两个权重均面向 15 个作业、8 台机器训练。默认 `allow_cross_scale=false`，
其他规模实例会被拒绝；如需跨规模使用，可显式设置 `allow_cross_scale=true`，
但调度质量未经当前权重验证。

## 目录与上传对应关系

```text
DRL_LNS_deploy/
├── service.py                    # TGAgent/BentoML 推理入口
├── drl_lns_inference.py          # 输入校验、模型加载、调度与 JSON 转换
├── config.json                   # 推理、环境、网络和 LNS 配置
├── requirements.txt              # 模型运行依赖
├── input_schema.json             # 平台输入 Schema
├── output_schema.json            # 平台输出 Schema
├── test_input.json               # 可直接粘贴到测试页的完整输入
├── README.md                     # 本说明
├── model/                        # 两个 PyTorch 权重
│   ├── save_best_15_8_110.pt
│   └── lns_policy_15_8.pt
├── PPO_model.py                  # 构造阶段网络与 PPO 定义
├── mlp.py                        # Actor/Critic 组件
├── drl_construct.py              # DRL 初始解采样
├── common/                       # 实例加载
├── env/                          # FJSP 与 LNS 环境
├── eval/                         # 调度评估与多目标指标
├── graph/                        # HGNN 与 LNS-HGNN
└── lns/                          # 大邻域搜索求解器
```

上传时保持上述相对结构。`service.py` 使用 `Path(__file__).parent` 定位部署
根目录，并优先从根目录读取 `config.json`、权重和运行时代码；如果 TGAgent 将
上传资源统一放入 `model/`，代码也会自动从该目录查找。

本部署包只保留模型调用相关逻辑，不包含 `train.py`、`train_lns.py`、
`validate.py`、PPO `update`/`evaluate` 等训练代码。平台只有 CPU 可用，
`requirements.txt` 因此固定安装 CPU 版 PyTorch，推理代码也只使用 `cpu`
设备，不包含 CUDA/GPU 分支。

## 接口

服务类名为 `DRLLNSDeploymentService`，API 方法名为 `schedule`。

必填字段为 `raw_lines` 和 `additional_lines`，它们分别是同一个 FJSP 实例的
原始文件全文和附加信息文件全文。`test_input.json` 使用
`data_test1/1508/raw/15j_8m_001.fjs` 与 `data_test1/1508/add/15j_8m_001.fjs`
的真实文件内容。

```json
{
  "instance_name": "15j_8m_001",
  "raw_lines": "15 8 4.53\n<15 行作业数据>",
  "additional_lines": "<15 行加工能耗>\n<15 行作业特征>\n<运输时间矩阵>\n<运输能耗矩阵>",
  "num_samples": 2,
  "seed": 42,
  "lns_time_limit_seconds": 10
}
```

字段说明：

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `raw_lines` | string | 是 | `raw/*.fjs` 文件全文 |
| `additional_lines` | string | 是 | 对应的 `add/*.fjs` 文件全文 |
| `instance_name` | string | 否 | 展示名称，默认 `instance` |
| `num_samples` | integer | 否 | DRL 初始解采样条数，范围 `1-100`，默认 `10` |
| `seed` | integer | 否 | 随机种子，默认 `0` |
| `lns_time_limit_seconds` | number | 否 | LNS 搜索时间预算，范围 `0.1-300`，默认 `60` |
| `allow_cross_scale` | boolean | 否 | 是否允许非 15x8 规模，默认 `false` |

## 返回内容

成功时返回 JSON，主要字段如下：

- `objectives`：最终调度的 `makespan`、`energy`、`penalty`，均为越小越好。
- `init_objectives`：DRL 初始解的三项目标。
- `fifo_objectives`：FIFO_SPT 基准的三项目标。
- `lns_iterations`、`lns_improvements`：LNS 实际迭代次数和接受改进次数。
- `lns_pick`：最终候选来自 `init` 还是 `lns`。
- `schedule`：每道工序的机器编号、开始时间、结束时间和加工时间；
  `job_id`、`operation_index`、`operation_id` 和 `machine_id` 均从 0 开始。

输出 Schema 与实际返回字段保持一致，修改返回字段时必须同步修改
`output_schema.json`。

## 本地检查

不安装运行依赖时，可以先检查 Python 语法和 JSON 结构：

```bash
cd DRL_LNS_deploy
python3 -m py_compile service.py drl_lns_inference.py PPO_model.py mlp.py drl_construct.py
python3 -m py_compile common/*.py env/*.py eval/*.py graph/*.py lns/*.py
python3 -m json.tool config.json >/dev/null
python3 -m json.tool input_schema.json >/dev/null
python3 -m json.tool output_schema.json >/dev/null
python3 -m json.tool test_input.json >/dev/null
```

完整推理测试需要安装 `requirements.txt` 中的依赖，然后在能够导入
`bentoml` 和 `torch` 的环境中启动服务。

## 部署前检查清单

- `service.py` 已保存，并使用 `@bentoml.service(image=image)`。
- `schedule` API 已保存，HTTP 测试时使用平台生成的对应路由。
- `model/save_best_15_8_110.pt` 和 `model/lns_policy_15_8.pt` 均已上传。
- `config.json` 已上传，网络维度与两个权重严格一致。
- 运行时代码目录与 `service.py` 保持同级且完整。
- `requirements.txt` 已上传，且 `service.py` 引用了该文件。
- 输入 Schema、输出 Schema 已填写。
- `test_input.json` 包含全部必填字段。
- 测试页返回 `success: true` 和 `feasible: true`。

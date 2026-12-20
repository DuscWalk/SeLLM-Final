# 改对一条，记住其余：Gated DeltaNet 的记忆更新与干扰

| 姓名 | 学号 | 负责模块 |
|---|---|---|
| 待补充 | 待补充 | 方案设计、算法实现、训练评测、性能分析与文档 |

写入 `A=17, B=23`，再把 `A` 改为 `91`。同一段历史，分两次独立提问：能读出新的 `A=91`，也能保留原来的 `B=23` 吗？本项目用这对问题区分**改写失败、读到旧值和误伤其他记忆**。

复现对象为 Yang、Kautz、Hatamizadeh 的 [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464v3)（ICLR 2025）。范围是更新规则与分块并行算法。小模型的成对改写、RESET 和 TinyStories 实验是本项目的独立设计。

**当前状态：实验准备。** 已有[实验协议](docs/protocol.md)、[论文导读](papers/README.md)、[评测样本生成器](gdnlab/probes.py)、[成对指标](gdnlab/metrics.py)与离线预算估算。训练、模型评测与性能数据待完成。字典回放和手工测试用于验证标签及统计逻辑，不代表模型准确率。

## 在干净环境中检查

Python 3.11+，当前检查只用标准库。以下命令在仓库根目录执行，不启动训练或申请 GPU。

```bash
python3 -m unittest discover -s tests -v
python3 scripts/budget.py recall --gpu-hour 2.19 --budget 12
python3 scripts/budget.py lm --gpu-hour 2.10 --budget 24
```

`--gpu-hour` 是举例的每小时 GPU 价格（美元）。估算另计 2 个物理 CPU 核和 8 GiB 内存。可用 `--tps` 按输出顺序传入各架构的端到端 tokens/s，或用 `--steps` 试算缩小的方案。估算超预算时返回码为 1。

查看一对开发集输入。四个分支只给出待问的键与标准答案，答案不追加到输入中：

```python
from gdnlab.probes import make_probe

p = make_probe(7, split="dev", keys=32, length=512, changes=1)
for name, q in (("control A", p.control_a), ("control B", p.control_b), ("edit A", p.a), ("edit B", p.b)):
    print(name, "query:", q.tokens[-1], "label:", q.label)
```

论文可选下载，首次下载需 `curl`。PDF、提取文本和数据集均保留在本地。

```bash
python3 scripts/papers.py          # 校验已有文件，仅下载缺少的版本，生成离线索引
python3 scripts/papers.py --check  # 仅校验 SHA-256，完全离线
python3 scripts/papers.py --text   # 另提取带页码文本，需 Poppler
```

## 将报告的结果

1. 逐步递推与分块计算的输出、末状态、梯度误差，含跨块续算与非整块长度。
2. 五组架构的联合成功率、误伤分子和分母、旧值回答率；按键数、距离和改写次数分组。
3. 同一数据顺序和 token 预算下的验证集困惑度、训练开销，以及预填充与解码的速度和显存。

## 数据与引用

- 合成探针参考 [Zoology 的 MQAR](https://arxiv.org/abs/2312.04927v1)，加入最后一次写入的配对干预；分块算法参考 [DeltaNet](https://arxiv.org/abs/2406.06484v6) 和主论文。更多相关工作及页码见[阅读路线](papers/README.md)。
- [分块推导与手算检查](docs/chunk-notes.md) 对照 [Flash Linear Attention 的参考实现](https://github.com/fla-org/flash-linear-attention/blob/39f2d4029eb29a16d963b39dda20a2a0cfdad0f7/fla/ops/gated_delta_rule/naive.py)（MIT）。
- 语言建模计划使用 [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) 中的 `TinyStoriesV2-GPT4-{train,valid}.txt`，许可证 [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)。

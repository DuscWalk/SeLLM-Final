# 实现说明

## 三条独立数值路径

- [`ops.py`](../gdnlab/ops.py) 自写逐步递推和分块三角求解。不依赖外部线性注意力库，`g` 始终表示逐 token 的 $\log\alpha$；Q 不额外缩放。两个接口都返回末状态，支持反向传播。详见[推导](chunk-notes.md)。
- [`decode.py`](../gdnlab/decode.py) 自写 Triton 单 token 融合算子。每个 program 拥有一个 batch-head 的 8 行值通道和全部键通道，独立完成衰减、纠错、写入和读出。状态不原地修改，方便分支提问。键维向上补齐到 2 的幂，对无效行列掩码。只用于推理。
- [`backend.py`](../gdnlab/backend.py) 大规模训练借用 [FLA / fla-core 0.6.2](https://pypi.org/project/fla-core/0.6.2/)（[源码与 MIT 许可](https://github.com/fla-org/flash-linear-attention)）的 `chunk_gated_delta_rule` 和 `chunk_simple_gla`。后者传入 $\beta v$，前者传独立 beta。适配层显式转置 K×V 状态，设置 `scale=1`。BF16 向量、FP32 门、FP32 末状态；FLA 分块内部会用低精度中间量，须实测而非假定逐位一致。

纯算子验收（在仓库根目录，Linux x86-64、Python 3.13）：

```bash
python -m scripts.check_ops --adapter --output results/operators.json
TRITON_INTERPRET=1 python -m scripts.check_kernel  # CPU 解释器，FP32
python -m scripts.check_kernel                      # 指定 SM80/90，离线编译 BF16
```

[FP64 原始对拍](../results/operators.json)覆盖块长 16/32，每档长度为 `1,C-1,C,C+1,2C,2C+5`，两种修正设置，B=2、H=3、键维 11、值维 7、非零初态。输出/状态同时接固定随机余切向量，取六组输入梯度的最大绝对误差。`--adapter` 的 CPU 检查是 FLA 朴素递推和加法模拟，不能代替 GPU 内核验收。

## 数据

[训练生成器](../gdnlab/data.py)每条样本内随机选不重复的键，独立生成噪声、写入历史，再附上若干 `ASK,key`，监督各个待问键位置。答案不回填。训练采用多问以增加监督密度；正式评测仍是每个分支独立单问。课程按更新编号而非训练精度切换：

| 从零计的更新 | 序列长 | 不同键 | 每条问题数 |
|---|---:|---|---:|
| 0–63 | 64 | 6 | 4 |
| 64–159 | 128 | 8/16 | 8 |
| 160–319 | 256 | 8/16/32 | 8 |
| ≥320 | 512 | 8/32/32/64 等概率抽一个槽 | min(16, 键数) |

从第二档加入重复或改写，从第三档起每步以 20% 概率加入 RESET。查询选取一部分改写键和其余不变键，并打乱顺序；没有直接重置状态的代码。输入和监督单独散列，训练种子、更新编号确定数据，与模型或验证调用顺序无关。正式测试清单按 `evaluation_grid()` 遍历，每例依次序列化 A、B、对照 A、对照 B（缺省跳过），每路为输入后接标签，小端 uint16；SHA-256 为 `bd1fe1c59c9618254df23aad86adedaebf071c3ac137da04dd0aa11b22c4a35b`。

语言建模采用固定 [GPT-2 BPE](https://github.com/openai/gpt-2) 合并表的前 8191 项（含 256 个单字节），另加 ID 8191 的 `<|endoftext|>`。用 [tiktoken 0.12.0](https://github.com/openai/tiktoken)（MIT）编码，不导入预训练参数。GPT-2 词表来源见 [OpenAI GPT-2 许可](https://github.com/openai/gpt-2/blob/master/LICENSE)。原始切分在一个故事中间断开；只处理完整分隔的故事，丢弃训练末段和验证首尾残片，剔除去首尾空白后与所用训练文档精确重复的验证文档。训练按原始顺序取 100,007,937 个 token，最后一个作为移位目标；不跨文件拼接。用种子置换 1024 长的非重叠窗口，批量 32，相邻窗口共享一个移位位置而不重复监督相同位置。独立验证集 6,190,594 个 token，从第二个起逐目标计 NLL，末批右填充的目标均忽略。每条窗口内部允许跨故事，保留分隔符。

```bash
python -m scripts.prepare_stories --download  # 或 --source 指向已下载两个 .txt 的目录
cmp data/stories/manifest.json configs/stories.json
```

[清单](../configs/stories.json)含两份原文及处理后字节的 SHA-256。原始 V2 数据来自 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)（CDLA-Sharing-1.0），仓库不分发语料。

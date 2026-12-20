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

从第二档加入重复或改写，从第三档起每步以 20% 概率加入 RESET。查询选取一部分改写键和其余不变键，并打乱顺序；没有直接重置状态的代码。按每步输入、监督的顺序共同累积 SHA-256，训练种子、更新编号确定数据，与模型或验证调用顺序无关。正式测试清单按 `evaluation_grid()` 遍历，每例依次序列化 A、B、对照 A、对照 B（缺省跳过），每路为输入后接标签，小端 uint16；SHA-256 为 `bd1fe1c59c9618254df23aad86adedaebf071c3ac137da04dd0aa11b22c4a35b`。

语言建模采用固定 [GPT-2 BPE](https://github.com/openai/gpt-2) 合并表的前 8191 项（含 256 个单字节），另加 ID 8191 的 `<|endoftext|>`。用 [tiktoken 0.12.0](https://github.com/openai/tiktoken)（MIT）编码，不导入预训练参数。GPT-2 词表来源见 [OpenAI GPT-2 许可](https://github.com/openai/gpt-2/blob/master/LICENSE)。原始切分在一个故事中间断开；只处理完整分隔的故事，丢弃训练末段和验证首尾残片，剔除去首尾空白后与所用训练文档精确重复的验证文档。训练按原始顺序取 100,007,937 个 token，最后一个作为移位目标；不跨文件拼接。用种子置换 1024 长的非重叠窗口，批量 32，相邻窗口共享一个移位位置而不重复监督相同位置。独立验证集 6,190,594 个 token，从第二个起逐目标计 NLL，末批右填充的目标均忽略。每条窗口内部允许跨故事，保留分隔符。

```bash
python -m scripts.prepare_stories --download  # 或 --source 指向已下载两个 .txt 的目录
cmp data/stories/manifest.json configs/stories.json
```

[清单](../configs/stories.json)含两份原文及处理后字节的 SHA-256。原始 V2 数据来自 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)（CDLA-Sharing-1.0），仓库不分发语料。

## 模型和训练

[`model.py`](../gdnlab/model.py) 为手写的 pre-norm 残差网络。输入嵌入和无偏置输出头绑定，RMSNorm 无可学习仿射参数。每层为一个混合器和一个 SwiGLU MLP。递推组用长 4 的逐通道因果卷积、SiLU、逐头 Q/K 单位化，$\beta=\sigma(W_b x+b_b)$，带遗忘时 $g=\log\alpha=-\operatorname{softplus}(W_g x+b_g)$。每头先做 RMSNorm，再乘 SiLU 输出门。未启用修正时仍学习 beta。额外遗忘投影最后初始化，保证同一任务同一训练种子的四个递推组共享参数从完全相同的值出发。训练组的开关训练时固定；推理时关门是单独的干预实验。原文 §3.4 脚注 4 使用 Mamba2 的 α 参数化；本项目采用简单的逐头投影加负 softplus，复现对象是状态更新式，不是原模型的全部实现。

| 任务 | 宽度 × 层数 × 头数 | FFN 宽（递推 / 注意力） | add、delta | gated_add、gated_delta | softmax |
|---|---|---|---:|---:|---:|
| 检索 | 256 × 3 × 4 | 640 / 736 | 2,601,740 | 2,604,824 | 2,622,464 |
| LM | 512 × 8 × 8 | 1216 / 1408 | 29,704,256（delta） | 29,737,088（gated_delta） | 29,884,416 |

**检索的先验。** 为减少学习纯粹的相邻 token 绑定所需的采样量，五组共用第一层的可训练初始化：K 复制 Q 投影，Q/V 初始读取当前位置，K 初始取前一位置加 0.03 倍当前位置（避免首位为零）。这利用了 `key,value` 相邻的语法，不使用标记位置、答案、配对角色或显式状态重置。后两层卷积随机初始化。递推遗忘偏置初值 −6，输出门偏置初值 1。Softmax 也用相同短卷积与归一化、在每头 1/4 维度用 RoPE，SDPA 点积缩放因子 14；它是有意保留全历史的外部参照。`--no-bind-init` 恢复随机卷积和独立 Q/K 初始化。

**语言建模。** 不使用上述绑定初始化，递推输出门无偏置，各头遗忘偏置从 −3 线性排到 −7。Softmax 为常规全头 RoPE + 因果 SDPA，按头维平方根倒数缩放，去掉检索专用短卷积和 Q/K 归一化。模型间参数差均在 1% 内，实际 FLOPs 和时延仍随混合器而变化。

[`train.py`](../gdnlab/train.py) 对全部可训练参数用 fused AdamW，$(\beta_1,\beta_2)=(0.9,0.95)$，权重衰减 0.1，梯度范数截断 1，无 dropout。先线性热身约 6% 步（最多 100），再按余弦降至峰值的 10%。峰值学习率默认检索 0.002，LM 0.0015。交叉熵以 FP32 计算，使用完整输出词表。每次更新记录损失、梯度、监督数、序列长、时长与学习率。评测批次按总输入位置上限 32,768 划分，互相独立。

## 硬件测量范围

[`speed.py`](../gdnlab/speed.py) 比较更新一步时的原生 PyTorch 和 Triton；二者均接收 BF16 的 Q/K/V、FP32 的门和状态，读出为 BF16，返回新的 FP32 状态。整网测速另用 LM 配置、固定种子随机权重，固定长度随机输入，`prefill` 建立缓存并只投影最后一位，`decode` 从同一缓存分叉出一个新 token，不逐样增长。递推缓存包含卷积历史与完整状态；Softmax 采用直接拼接 KV，因此端到端延迟包含拼接和重新分配，勿外推到分页或预分配 KV 系统。autocast 禁用权重缓存，避免不同调用间共享临时变量。

每个条件单列首次调用，随后预热 10 次、50 次逐次同步墙钟、另 50 次 CUDA events，报告中位数和 P95。首次指当前形状的计时调用，可能命中前序编译或正确性检查缓存；全新环境建立时间另计。显存分别记录 `max_memory_allocated`、`max_memory_reserved` 和缓存逻辑字节数；前两者只涵盖 PyTorch 分配器，不能当作驱动层全设备占用。另存 Triton 生成的自动调优时间 JSON 供同卡后续调用复用，不拷贝编译二进制。

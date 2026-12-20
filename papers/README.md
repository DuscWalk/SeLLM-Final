# 论文阅读路线

从仓库根目录执行 `python3 scripts/papers.py`，即可在 `papers/` 得到固定版本的 PDF 和可离线点击的 `index.local.md`。加 `--text` 可在 `text/` 下生成带页码的可检索文本（需 Poppler 的 `pdftotext` 和 `pdfinfo`）。页码按 PDF 文件计；公式和图表以 PDF 为准。

## 先读这 22 页里的 6 页

Songlin Yang、Jan Kautz、Ali Hatamizadeh：[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/pdf/2412.06464v3)（ICLR 2025，arXiv v3）。对应 Stanford CS336 Spring 2026 第 4 讲第 4–11 页。下面的顺序从要实现的更新式出发，再读实验和证明。

| 页 | 阅读目标 | 对应本项目的检查项 |
|---|---|---|
| [4](https://arxiv.org/pdf/2412.06464v3#page=4) | §3.1 式 (10) | 固定状态方向为值维 × 键维，先衰减再修正；输出读取更新后的状态。 |
| [5](https://arxiv.org/pdf/2412.06464v3#page=5) | 表 1、表 2 和 §3.2 | 分清全局遗忘与定向修正。在简单上下文与有干扰上下文里，两种机制各自损失了什么？ |
| [6](https://arxiv.org/pdf/2412.06464v3#page=6) | §3.3–3.4 | 分块内的严格下三角系统、块间传递；区分递推核心和外层卷积、归一化、输出门。 |
| [7](https://arxiv.org/pdf/2412.06464v3#page=7) | 图 1、表 3 | 确定哪些模块应在消融组之间保持一致。 |
| [21](https://arxiv.org/pdf/2412.06464v3#page=21) | 附录 A | 对照扩展 WY 表示的推导。文中只写第一块；实现须验证非零初始状态。 |
| [22](https://arxiv.org/pdf/2412.06464v3#page=22) | 表 S.1 | 核对短卷积、输出门、归一化和头维的影响，避免把外围结构差异算成更新规则的效果。 |

## 遇到具体问题时查这些

| 问题 | 论文与位置 |
|---|---|
| 三角求解和块边界从何而来？ | [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/pdf/2406.06484v6#page=4)，pp. 4–6、[p. 25 伪代码](https://arxiv.org/pdf/2406.06484v6#page=25)。这是不带衰减的 DeltaNet。 |
| 如何设计不泄漏答案的检索任务？ | [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/pdf/2312.04927v1#page=6)，p. 6 定义 3.1、p. 8 图 2。我们的成对改写和 RESET 属于扩展。 |
| 写入为何会改变其他键的读出？ | [Interference-Aware DeltaNet for Streaming Data](https://arxiv.org/pdf/2611.34985v1#page=5)，p. 5 §3.3、[p. 13 合成干扰实验](https://arxiv.org/pdf/2611.34985v1#page=13)。对照已有干扰分析与我们的行为指标。 |
| 若擦除和写入可以独立控制呢？ | [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/pdf/2605.22791v2#page=3)，p. 3 §2.2、p. 8 表 3。仅作讨论，注意其状态矩阵方向。 |
| 为什么注意力能写成递推？ | [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/pdf/2006.16236v3#page=3)，pp. 3–5。 |
| 衰减与并行计算怎样结合？ | [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/pdf/2405.21060v1#page=16)，pp. 16–20，§5–6。 |
| 小模型语言建模用什么数据？ | [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/pdf/2305.07759v2#page=4)，p. 4 §2。 |

版本和摘要见 [SHA256SUMS](SHA256SUMS)。仓库只提供引用、检索指引和下载工具，论文原件归各自权利人所有。

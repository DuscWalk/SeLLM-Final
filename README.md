# Gated DeltaNet：算法复现、缩放预训练、记忆机制与 125M 推理效率研究

| 成员（GitHub） | 分工 |
|---|---|
| [DuscWalk](https://github.com/DuscWalk/SeLLM-Final) | 协议制定、算子与模型实现、语料与外评构建、预训练与消融、合成记忆实验、125M 系统画像、离线复现与报告撰写 |

> 2026 大模型技术基础课程大作业。所有模型从随机初始化训练，未使用预训练权重；编码与排错阶段使用了 AI 编程助手，实验设计、数值核验与结果审计均独立完成。完整报告见 [`docs/report.pdf`](docs/report.pdf)，实验协议见 [`docs/protocol-br.md`](docs/protocol-br.md)。

## 摘要

本项目复现 Yang 等人在 ICLR 2025 提出的 Gated DeltaNet（arXiv:2412.06464v3），独立实现逐步递推、带非零初态的扩展 WY 分块三角求解与单步 Triton 解码核，并在单卡 A100-80GB 上完成四组受控实验：FineWeb-Edu 50M 预训练（9 模型、3.6B tokens）与 Table S.1 消融、零样本外评与 2K→8K 外推检索、无先验合成记忆（15 模型）以及 125M E0–E3 推理效率剖分。在 4,206 篇独立 FineWeb-Edu 测试文档上，Full GDN 相对配对 DeltaNet 的三对种子 NLL 均值差为 −0.06565 ± 0.00918 nat/token（95% CI [−0.06639, −0.06495]），满足预注册 Tier I 门槛；其余实验分别厘清了遗忘门与 Delta 纠错在语言建模、长程检索、干扰压力下的分工，以及 125M 推理中缓存拷贝、掩码回退与主机调度的真实瓶颈。

## 选题背景与引言

标准 Softmax 注意力在长序列推理时面临 KV 缓存随长度线性膨胀、prefill 计算呈二次增长的问题。线性递推模型把历史压缩进固定大小的状态矩阵，读写复杂度与长度无关，但受限于有限状态容量：纯累加写入无法擦除旧值，仅做全局衰减又会在清除旧记录时连带削弱无关记忆。

Yang 等人在 *Gated Delta Networks: Improving Mamba2 with Delta Rule*（ICLR 2025）中将 Mamba-2 风格的逐头遗忘门与 DeltaNet 的定向纠错结合，提出 Gated DeltaNet（GDN）及交替滑动窗口混合架构 GatedDeltaNet-H1。本项目在单卡 A100-80GB 上完成 GDN 的算法级复现，并围绕四个具体问题展开受控实验：

1. 等参数、同语料、同优化器配置下，给 DeltaNet 加入逐头遗忘门能否在独立 FineWeb-Edu 测试集上稳定降低语言建模 NLL？
2. 在长文档外推（2K→8K）和检索（1K–8K）中，遗忘门、Delta 纠错与局部滑窗分别起什么作用？
3. 去掉所有先验绑定初始化后，衰减与纠错在无先验合成记忆、RESET 遗忘和干扰写入压力下如何交互？
4. 在 125M 规模下，GDN 与 Softmax 的推理延迟差距究竟有多少来自算法本身，又有多少来自缓存拷贝、掩码回退与主机调度？

## 方法与实现

每层每头维护状态矩阵 $S_t\in\mathbb{R}^{d_v\times d_k}$。记 $c\in\{0,1\}$ 为 Delta 纠错开关、$\alpha_t\in(0,1]$ 为遗忘门、$\beta_t\in(0,1)$ 为写入步长，遵循先衰减、再按衰减后读出纠错、最后写后读的更新顺序：

$$
U_t = \alpha_t S_{t-1},\qquad r_t = \beta_t(v_t - c\,U_t k_t),\qquad S_t = U_t + r_t k_t^\top,\qquad o_t = S_t q_t.
$$

- **自研核心实现**：逐步递推与带非零初态、块内衰减读出的扩展 WY 单位下三角求解（[`gdnlab/ops.py`](gdnlab/ops.py)）、单步原地与非原地 Triton 解码核（[`gdnlab/decode.py`](gdnlab/decode.py)）、Mamba-2 式衰减门 / 短卷积 / QK 归一化 / 输出门 / H1 交替 SWA 混合模型（[`gdnlab/model.py`](gdnlab/model.py)）、流式去重分片与评测管线（[`gdnlab/corpus.py`](gdnlab/corpus.py)、[`gdnlab/eval_br.py`](gdnlab/eval_br.py)、[`gdnlab/retrieval_br.py`](gdnlab/retrieval_br.py)）、无先验合成记忆与压力曲线（[`gdnlab/recall_v2.py`](gdnlab/recall_v2.py)、[`gdnlab/eval_recall_v2.py`](gdnlab/eval_recall_v2.py)）、125M E0–E3 推理剖分（[`gdnlab/sys_br.py`](gdnlab/sys_br.py)）。
- **外部内核与数值验收**：并行训练与长前缀计算通过 [`gdnlab/backend.py`](gdnlab/backend.py) 调用 `fla-core==0.6.2`（`chunk_gated_delta_rule`、`chunk_simple_gla`）；H1 的 SWA 调用 PyTorch 2.11 `varlen_attn`。自研分块与逐步递推在 24 组 FP64 梯度测试中最大绝对误差 $<10^{-14}$；A100 上 BF16 FLA、Triton 解码与逐步参考前反向相对 $L_2$ 误差 $\le 0.02$。
- **参数匹配与计算量边界**：50M 五架构参数量在 49.97M–49.99M 之间（最大差 0.041%），125M 三架构在 124.99M–125.21M 之间（最大差 0.177%）。50M × 400M tokens 的训练代理计算量 $6NT \approx 1.20\times 10^{17}$ FLOPs，约为原论文 1.3B × 100B 的 1/6,501，且采用 `expand_k=expand_v=1.0`。小规模结论仅在缩放协议下成立，不替代原论文规模的排名。

## 环境依赖与运行命令

### 1. 离线核验全部统计与重绘图表（无需 GPU、权重或网络）

只需 Python 3.11+ 与 `requirements-analysis.txt`（`numpy==2.4.4`、`matplotlib==3.11.2`、`torch==2.11.0` CPU 版）。仓库在 `results/br/` 中保存了 696 KB 的汇总表及压缩逐文档/逐对指标，不含原始语料或模型权重：

```bash
python -m pip install -r requirements-analysis.txt
python -m scripts.replay_br --figures docs/figures
```

该命令在 20 秒内重新核对全部 11 组模型参数量，在 4,206 篇 FineWeb-Edu 测试文档上重跑 10,000 次同步配对 bootstrap（seed 7401），在 3×512 对合成压力样本上重跑 10,000 次配对 AUC bootstrap（seed 7404），核验 125M 逻辑缓存公式并重新生成 `docs/figures/br_fig*.{pdf,png}`。

### 2. 运行全部离线单元测试

```bash
python -m unittest discover -s tests -v
```

共 170 项测试，覆盖 FP64 分块梯度、SWA 窗口边界、流式去重分片、合成数据 100% oracle 回放、Triton 解释器与模拟 CUDA Graph 校验，默认不发起任何云端请求。

### 3. 完整云端训练环境与报告编译

云端训练在 Linux + CUDA 13.0 + A100-80GB 上运行，依赖见 `requirements.txt`（PyTorch 2.11.0、Triton 3.6.0、fla-core 0.6.2、einops 0.8.2、Modal 1.7.1）。所有云端作业入口（`scripts/cloud.py`、`scripts/cloud_prep.py`）默认 dry-run，仅显式传 `--execute` 才提交。从仓库根目录重新编译报告 PDF：

```bash
xelatex -interaction=nonstopmode -output-directory=docs docs/report.tex
xelatex -interaction=nonstopmode -output-directory=docs docs/report.tex
```

## 实验结果

### 1. FineWeb-Edu 50M 预训练与外评（9 模型，共 3.6B tokens）

![FineWeb-Edu 50M 训练曲线与唯一主终点](docs/figures/br_fig1_lm_primary.png)

| 架构 | 种子 | 参数量 | Test NLL (PPL) | WikiText PPL | LAMBADA PPL / Greedy | PG-19 Δ(8K−2K) | Qasper* Δ(8K−2K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid H1 (`W=1024`) | 1101 | 49,981,500 | 3.1380 (23.06) | 36.85 | 43.19 / 15.49% | +0.0003 | +0.0001 |
| Full GDN | 3 种子均值 | 49,991,800 | **3.1371 (23.04)** | **36.85** | **42.26** / 13.11% | +0.0012 | **−0.0075** |
| Gated Add | 1101 | 49,991,800 | 3.1488 (23.31) | 38.14 | 46.48 / 12.34% | +0.0004 | −0.0048 |
| DeltaNet | 3 种子均值 | 49,971,240 | 3.2027 (24.60) | 39.94 | 56.09 / 10.98% | +0.0347 | +0.0153 |
| Softmax (RoPE) | 1101 | 49,971,200 | 3.2059 (24.68) | 38.97 | 50.52 / 15.54% | +2.0529 | +2.5694 |

唯一预注册主终点为 FineWeb-Edu 测试集（4,206 篇、4,995,941 内容 token）上 Full GDN 与 DeltaNet 的三对配对差（种子 1101/1202/1303）：三个差值依次为 −0.0551、−0.0708、−0.0711，均值 **−0.06565 ± 0.00918 nat/token**，10,000 次文档配对 bootstrap 95% 置信区间为 **[−0.06639, −0.06495]**，上界低于预注册阈值 −0.005，落入 Tier I。种子 1101 上，Gated Add 相比 DeltaNet 已贡献 −0.0486 nat 的改善，Full GDN 凭借 Delta 纠错再降 −0.0065 nat（95% CI [−0.0073, −0.0056]）。

WikiText-2 与 WikiText-103 官方测试集去重后 62/62 篇完全重合，不作为两个独立证据重复计分。Qasper 合格长文档仅 44 篇（低于 64 篇门槛），表中标 `*` 仅作探索参考。

### 2. Table S.1 早期单因素消融（80M tokens）与外评细节

![Table S.1 消融与 WikiText/LAMBADA 外评](docs/figures/br_fig2_external_ablation.png)

以 Full GDN 1101 在步 2,441（Dev NLL 3.6598，梯度裁剪 35/2441）为基线，同数据流、同学习率前缀下的三项单因素消融显示：去掉短卷积虽只减少 0.12% 参数，却造成最大损失（+0.0864 nat）且裁剪次数翻倍（76/2441）；去掉输出门损失 +0.0777 nat（同时减少 5.24% 参数，存在容量混杂）；将 Q/K 归一化由 L2 改为 L1 仅增加 +0.0056 nat。

### 3. 长文档外推（2K→8K）与检索（1K–8K）

![PG-19 与 Qasper 2K-8K 长文外推](docs/figures/br_fig3_long_context.png)

![1K-8K 检索与深度热图](docs/figures/br_fig4_retrieval_1k8k.png)

| 架构（种子 1101） | 1K 贪心 / 16候选 | 2K 贪心 / 16候选 | 4K 贪心 / 16候选 | 8K 贪心 / 16候选 | 8K 键值置换跟随率 |
|---|---:|---:|---:|---:|---:|
| Full GDN | 0.0% / 100.0% | 0.0% / 100.0% | 0.0% / 100.0% | 0.0% / **100.0%** | **100.0%** |
| DeltaNet | 0.0% / 100.0% | 0.0% / 100.0% | 0.0% / 100.0% | 0.0% / **100.0%** | **100.0%** |
| Gated Add | 0.8% / 68.0% | 0.0% / 41.4% | 0.0% / 21.1% | 0.0% / 14.8% | 10.9% |
| Hybrid H1 (`W=1024`) | 89.8% / 100.0% | 46.9% / 54.7% | 25.0% / 31.2% | 20.3% / 29.7% | 29.7% |
| Softmax (RoPE) | 69.5% / 100.0% | 44.5% / 100.0% | 0.0% / 5.5% | 0.0% / 2.3% | 7.8% |

1K–8K 检索呈现出三种不同的行为模式：Full GDN 与 DeltaNet 在 8K 全深度保持 100% 条件似然命中（移除 needle 跌回 7%–11% 机会值，置换键值 100% 跟随），但开放贪心生成停在 0%——逐 token 检查表明模型在重复背景句末尾优先续写高频背景词，属于记忆保留与自由解码的分离。Gated Add 缺乏 Delta 纠错，检索率随距离跌至 14.8%，说明衰减门主要改善语言建模困惑度，长程精确检索依赖 Delta 纠错。Softmax 超出 2048 训练长度后因未缩放 RoPE 连 90% 近端也崩塌；Hybrid H1 则在 `W=1024` 窗内（4K/8K 的 90% 深度）继续保持 100% 条件似然与 81%–100% 贪心拷贝，窗外退回机会值。

### 4. 无先验合成记忆（`recall_v2b`，15 模型）

![recall_v2b OOD 网格、压力曲线与键多样性控制](docs/figures/br_fig5_recall_v2b_mechanisms.png)

初版种子 4101 试跑（`results/br/recall_v2_diagnostic.csv`）在 LM 默认快衰减初始化（$\alpha\approx 0.83$/token）与过早引入 50% RESET 下未能收敛（GDN 为 0.000，裁剪率 >94%）。修订后的 `recall_v2b` 保持零 `bind_init`、标准 Softmax、四格 RESET 25% 平衡与总步数 3,072 不变，仅调整前段课程节奏、长程衰减初始化（$\alpha\approx 0.995$）和输出门偏置。

在三套种子（4101/4202/4303）× 512 对冻结干扰样本（$m\in\{0,32,128,384\}$）上，**GDN − DeltaNet 配对压力 AUC 为 +0.0644 ± 0.0398**（3/3 种子为正，95% CI **[+0.0431, +0.0855]**）。Gated Add 虽在无干扰 RESET 上达 98.5%，但在压力曲线上 AUC 仅 0.1624（低于纯 Add 的 0.3411），因为缺少 Delta 定向改写迫使其用强衰减冲刷旧值，连带抹除无关键 B。键多样性控制（固定 $m=128$）进一步区分了写入次数与键种类：同键重写 128 次（$d=1$）时 Delta 与 GDN 通过秩-1 投影保持 99.6%–99.7%，Add 崩至 12.2%；当 $d=96$ 超过 $d_h=64$ 维度上限后，GDN（17.1%）仍维持 DeltaNet（6.8%）的 2.5 倍。去除短卷积的 3 层标准 Softmax 在相同 3,072 步课程下 3/3 种子均未形成 induction circuit（AUC 0.000），按协议原样保留。

### 5. 125M E0–E3 推理效率与瓶颈拆解（A100-SXM4-80GB）

![125M 逻辑缓存、Prefill 缩放与 128 步解码对比](docs/figures/br_fig6_sys125m_scaling.png)

![125M E0-E3 四档优化与瓶颈拆解](docs/figures/br_fig7_sys125m_tiers.png)

在 `B=8, L=32K` 上，GDN 逻辑缓存仅 37.3 MiB（比 Softmax 的 9.00 GiB 小 247 倍），H1 为 162.6 MiB（小 56.7 倍）；通过校验的 E3 CUDA Graph prefill 延迟为 H1 665 ms < GDN 870 ms < Softmax 1,177 ms。Softmax 全部 120/120 格 E0–E3 实测表明，E0 解码缓慢（4,318 ms）有 76% 来自 `torch.cat` 拷贝，改用预分配索引写（E1）后降至 1,049 ms（4.12× 加速），与同配置 P3-B 中 GDN E0（844 ms）的实际差距收窄为 1.24×；E2/E3 为固定形状引入布尔掩码反而导致 PyTorch SDPA 回退掩码路径（2,902 ms），而在主机调度主导区（`B=1, L=2K`），E0→E3 单调提速 2.63×（947→360 ms）。

在 12 层随机权重 125M BF16 网络的 64 步解码全前缀重算校验中，GDN 的 E1/E2 原地 Triton 解码与 E0 逐位一致（误差 0.000000，FP32 CPU 精度 $<10^{-5}$），但 64 步递推相对一次性 FLA 分块 prefill 累积了 0.087–0.101 的 BF16 舍入漂移（连 E0 本身也超过 0.05 门槛）。按协议门控规定，未对这 160 格计入未过检加速比，原文记录于 `results/br/sys_125m_cells.csv`。

## 仓库结构

- `gdnlab/`：核心算子、模型、数据流、训练、评测与 125M 系统剖分代码
- `scripts/`：数据准备、检索配方构造、云端入口、`export_br_results.py`、`replay_br.py`、`figures_br.py`
- `configs/`：冻结的 1K/2K 与 4K/8K 检索配方及全部评测目标清单
- `results/br/`：B-R 精简汇总表与压缩复算数组（696 KB）；`results/` 根目录保留项目前期 30M TinyStories 与绑定初始化历史归档，未混入主结论
- `tests/`：170 项离线单元测试
- `docs/`：[`report.pdf`](docs/report.pdf)、[`report.tex`](docs/report.tex)、[`protocol-br.md`](docs/protocol-br.md)、[`chunk-notes.md`](docs/chunk-notes.md)、[`figures/`](docs/figures/)

## 参考资料与开源许可证

- **复现论文**：Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. [arXiv:2412.06464v3](https://arxiv.org/abs/2412.06464v3)
- **开源内核与框架**：`fla-core==0.6.2`（[FlashLinearAttention](https://github.com/fla-org/flash-linear-attention)，MIT License）、PyTorch 2.11.0（BSD-3-Clause）、Triton 3.6.0（MIT License）
- **分词器与语料（均锁定免鉴权公开 Hugging Face revision，原始数据不随仓库分发）**：
  - `TinyLlama/TinyLlama_v1.1`（`ff3c701f2424c7625fdefb9dd470f45ef18b02d6`，Apache-2.0）
  - `HuggingFaceFW/fineweb-edu` `sample/10BT`（`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`，ODC-By）
  - `Salesforce/wikitext`（`b08601e04326c79dfdd32d625aee71d232d685c3`，CC-BY-SA-3.0 / GFDL）
  - `EleutherAI/lambada_openai`（`900124bf3b8235c6daf21033af9948b3f07346c4`，MIT）
  - `emozilla/pg19`（`d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4`，Apache-2.0）
  - `allenai/qasper`（`fdc9d8214fbab5dd782958601db4d678e6934a54`，CC-BY-4.0）

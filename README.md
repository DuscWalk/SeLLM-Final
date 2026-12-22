# Gated DeltaNet：算法级复现、缩放预训练、记忆机制与 125M 系统效率实证研究

| 姓名 | 学号 | 负责模块 |
|---|---|---|
| 待补充（GitHub：DuscWalk） | 待补充 | 单人完成：研究协议冻结、核心算子与模型实现、FineWeb-Edu 与外评构建、50M/3.6B 预训练与消融、合成记忆机制实验、125M E0–E3 系统效率画像、离线复现与报告撰写 |

> **2026 大模型技术基础课程大作业（单人独立完成）。** 本项目严格遵循冻结研究协议 [`docs/protocol-br.md`](docs/protocol-br.md)，全部模型从随机初始化训练，未使用任何预训练权重；开发过程中借助 Codex / AI 助手辅助工程编码与排错，全部实验设计、数值核验与结果审计均独立把关。

---

## 一、核心结论一览（预注册指标 · 全部可离线一键复算）

本项目对 **Gated DeltaNet**（Yang, Kautz, Hatamizadeh, ICLR 2025, [arXiv:2412.06464v3](https://arxiv.org/abs/2412.06464v3)）进行算法级复现与四维受控实证研究（缩放预训练计算量约原论文 1.3B×100B 的 **1/6,501**，严格不以小规模排名替代原规模结论）：

1. **语言建模唯一主终点达预注册 Tier I（50M × 400M tokens，9 模型 / 3.6B tokens）：** 在独立 FineWeb-Edu 测试集（4,206 篇 / 4,995,941 内容 token）上，Full GDN 相对配对 DeltaNet 的三对种子（`1101 / 1202 / 1303`）NLL 差值均为负：`[-0.0551, -0.0708, -0.0711]`，均值 **$\bar\Delta = -0.06565 \pm 0.00918$ nat/token**，10,000 次同步文档配对 bootstrap 95% CI 为 **`[-0.06639, -0.06495]`**（上界远低于预注册阈值 $-\epsilon = -0.005$，稳定落入 **Tier I**）。五架构（种子 1101）排名：**Hybrid H1 (`3.1380`) < Full GDN (`3.1423`，三核均值 `3.1371`) < Gated Add (`3.1488`) < DeltaNet (`3.1974`) < Softmax (`3.2059`)**。
2. **外评与 Table S.1 消融一致印证：** WikiText-2/103（62/62 重合文档）与 LAMBADA（5,153/5,153，100% 覆盖）上 GDN 3/3 种子稳定优于 DeltaNet；80M 早期单因素消融（步 2,441）表明去短卷积伤害最大（**`+0.0864 nat`** 且梯度裁剪翻倍 `35 → 76`），去输出门次之（`+0.0777 nat`，含 `−5.24%` 参数混杂），L1 替代 L2 影响轻微（`+0.0056 nat`）。
3. **长文外推与 1K–8K 检索揭示三重机制分离：** 在 PG-19（95 本，PASS）与 Qasper（44 篇，诚实标为 `passed=false`）的 `2K → 4K → 8K` 同目标外推中，未缩放 RoPE Softmax 崩塌（`+1.78..+2.57 nat`），DeltaNet 轻微漂移（`+0.018..+0.042`），而 **Full GDN 与 Hybrid H1 保持平稳乃至改善（Qasper GDN `-0.0044`）**。在 1K/2K/4K/8K 检索中，GDN 与 DeltaNet 的 16 候选条件似然在 **8K（4× 训练长度）全深度保持 100.0%**（`keyed_permuted` 100% 跟随），但贪心生成为 `0.0%`（背景重复解码陷阱，构成显著的**记忆与解码分离**）；Gated Add 随距离崩塌至 `14.8%`；Hybrid H1 呈清晰 `W=1024` 窗口边界（窗内 100% 检索与 81–100% 贪心，窗外退回机会值）；Softmax 超 2K 后全深度崩塌至 `2.3%`。
4. **无先验合成记忆（`recall_v2b`，3 种子 × 5 架构，零 `bind_init`）与键多样性几何：** 在冻结干扰压力曲线（`m=0,32,128,384`，512 对）上，**GDN − DeltaNet 配对压力 AUC = `+0.0644 ± 0.0398`**（3/3 种子严格为正，95% CI **`[+0.0431, +0.0855]`**）。`m=128` 下改变干扰键种类 `d=1/32/96` 揭示了线性状态更新几何：`d=1` 时 Delta/GDN 达 **99.6–99.7%** 而 Add/Gated Add 崩至 `12.2–12.5%`；超容量 `d=96 > d_h=64` 时 GDN（`17.1%`）仍为 DeltaNet（`6.8%`）的 **2.5 倍**，而 Gated Add 缺乏 Delta 纠错靠激进衰减反而误伤未触及键 B（AUC 仅 `0.1624`）。
5. **125M E0–E3 系统效率画像（A100-80GB）：** 在 `B=8, L=32K` 上，逻辑缓存从 Softmax **9.00 GiB** 降至 H1 **162.6 MiB（56.7×）** 与 GDN **37.3 MiB（247×）**；验证通过的 E3 CUDA Graph Prefill 延迟 **H1 (`665 ms`, 1.77×) < GDN (`870 ms`, 1.35×) < Softmax (`1,177 ms`)**。Softmax 120/120 格 E0–E3 完整实验证明：E0 `torch.cat` 拷贝并非注意力下界（E1 预分配索引写将 `B=8, L=32K` 128 步解码从 `4,318 ms` 降至 **`1,049 ms`，4.12× 加速**），而静态布尔掩码导致 E2/E3 回退掩码 SDPA（`2,902 ms`）；在主机调度受限区（`B=1, L=2K`），E0→E3 单调提速 **2.63×（`947 → 360 ms`）**。同时我们严格执行 §7.2 数值门控，诚实记录了 12 层随机权重 125M BF16 递推在 64 步处相对全前缀 FLA 分块的正常累积舍入漂移（`rel=0.056–0.101`，E0/E1/E2 彼此一致）。

![FineWeb-Edu 50M 训练曲线与唯一主终点 Tier I 结论](docs/figures/br_fig1_lm_primary.png)

**核心文档导航：**
[完整实验报告 PDF (`docs/report.pdf`)](docs/report.pdf) · [B-R 冻结协议 (`docs/protocol-br.md`)](docs/protocol-br.md) · [扩展 WY 推导 (`docs/chunk-notes.md`)](docs/chunk-notes.md) · [精简结果表 (`results/br/`)](results/br/) · [论文阅读路线 (`papers/README.md`)](papers/README.md)

---

## 二、一条命令离线核验全部结果与图表（无需 GPU / 权重 / 云账号）

仓库仅保留轻量级统计汇总与压缩逐文档/逐对指标（`results/br/` 共 696 KB，不含任何原始文本、权重或密钥）。在仓库根目录使用 Python 3.11+ 与 `numpy` + `matplotlib` 即可在 20 秒内独立重算全部参数量、10,000 次 bootstrap 置信区间、Tier I 判据并重新绘制全部 7 张矢量图：

```bash
python -m pip install -r requirements-analysis.txt
python -m scripts.replay_br --figures docs/figures
```

运行全部离线单元测试（不触发任何云端请求，CPU 仅测极小网络）：

```bash
python -m unittest discover -s tests -v
```

---

## 三、原论文逐项映射与主要实验数据

### 3.1 算法与组件复现映射（arXiv:2412.06464v3）

对每层每头维护状态 $S_t \in \mathbb{R}^{d_v \times d_k}$，先衰减、再按衰减后读出做 Delta 纠错、最后写后读：

$$
U_t = \alpha_t S_{t-1},\qquad r_t = \beta_t (v_t - c\,U_t k_t),\qquad S_t = U_t + r_t k_t^\top,\qquad o_t = S_t q_t.
$$

- **自研核心实现**：逐步递推与带非零初态、块内衰减读出的扩展 WY 单位下三角求解（[`gdnlab/ops.py`](gdnlab/ops.py)）、单步原地/非原地 Triton 融合解码核（[`gdnlab/decode.py`](gdnlab/decode.py)）、Mamba-2 式衰减门 / 短卷积 / QK 归一化 / 输出门 / 交替 SWA 混合架构 H1（[`gdnlab/model.py`](gdnlab/model.py)）、流式去重分片与外评管线（[`gdnlab/corpus.py`](gdnlab/corpus.py), [`gdnlab/eval_br.py`](gdnlab/eval_br.py), [`gdnlab/retrieval_br.py`](gdnlab/retrieval_br.py)）、无先验合成记忆四格 RESET 与压力曲线（[`gdnlab/recall_v2.py`](gdnlab/recall_v2.py), [`gdnlab/eval_recall_v2.py`](gdnlab/eval_recall_v2.py)）、125M E0–E3 系统效率画像（[`gdnlab/sys_br.py`](gdnlab/sys_br.py)）。
- **外部加速边界**：并行训练与长前缀计算通过 [`gdnlab/backend.py`](gdnlab/backend.py) 调用 `fla-core==0.6.2`（`chunk_gated_delta_rule` / `chunk_simple_gla`），并经 FP64 梯度对拍（`atol=1e-8`）及 A100 BF16 跨路径对拍（`rel_l2 <= 0.02`）独立验收；H1 的 SWA 使用 PyTorch 2.11 `varlen_attn`（5/5 层实走验证）。

### 3.2 50M FineWeb-Edu 预训练、外评与 Table S.1 消融

| 架构 | 种子数 | 总参数量 | FineWeb-Edu Test NLL (PPL) | WikiText-2/103 PPL | LAMBADA PPL / Greedy | PG-19 Δ(8K−2K) | Qasper* Δ(8K−2K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid H1 (`W=1024`)** | 1 (1101) | 49,981,500 | **3.1380** (23.06) | **36.85** | 43.16 / **15.49%** | **+0.0003** | +0.0001 |
| **Full GDN** | 3 (`1101/1202/1303`) | 49,991,800 | **3.1371** (23.04) | **36.85** (36.0–37.6) | **42.33** / 13.10% | +0.0061 | **−0.0044** |
| **Gated Add** | 1 (1101) | 49,991,800 | 3.1488 (23.31) | 38.14 | 46.48 / 12.34% | +0.0006 | −0.0031 |
| **DeltaNet** | 3 (`1101/1202/1303`) | 49,971,240 | 3.2027 (24.60) | 39.94 (39.1–40.7) | 55.98 / 10.99% | +0.0415 | +0.0181 |
| **Softmax (RoPE)** | 1 (1101) | 49,971,200 | 3.2059 (24.68) | 38.97 | 50.54 / **15.54%** | +2.0532 | +2.5677 |

> `*` Qasper 合格长文档共 44 篇（低于 §4.2 的 64 篇门槛），按协议诚实标注 `passed=false` 仅作探索参考。WikiText-2 与 WikiText-103 官方测试集去重后 62/62 篇完全重合，不重复计为独立证据。

![Table S.1 消融与 WikiText/LAMBADA 外评](docs/figures/br_fig2_external_ablation.png)

![PG-19 与 Qasper 2K–8K 长文外推](docs/figures/br_fig3_long_context.png)

### 3.3 S-NIAH-1 与 16 候选条件似然（1K / 2K / 4K / 8K，种子 1101）

| 架构 | 1K 贪心 / 16候选 | 2K 贪心 / 16候选 | 4K 贪心 / 16候选 | 8K 贪心 / 16候选 | 8K `keyed_permuted` 跟随率 |
|---|---:|---:|---:|---:|---:|
| **Full GDN** | 0.0% / **100.0%** | 0.0% / **100.0%** | 0.0% / **100.0%** | 0.0% / **100.0%** (`+8.94`) | **100.0%** |
| **DeltaNet** | 0.0% / **100.0%** | 0.0% / **100.0%** | 0.0% / **100.0%** | 0.0% / **100.0%** (`+11.00`) | **100.0%** |
| **Gated Add** | 0.0% / 68.0% | 0.0% / 41.4% | 0.0% / 21.1% | 0.0% / 14.8% | 10.9% |
| **Hybrid H1 (`W=1024`)** | **89.8%** / **100.0%** | **46.9%** / 54.7% | **25.0%** / 31.3% | **20.3%** / 29.7% (90%: **81.3%/100%**) | 29.7% (90%: **100%**) |
| **Softmax (RoPE)** | 69.5% / **100.0%** | 44.5% / **100.0%** | 0.0% / 5.5% | 0.0% / 2.3% | 7.8% |

![1K-8K 检索三重机制分离与深度热图](docs/figures/br_fig4_retrieval_1k8k.png)

### 3.4 无先验合成记忆（`recall_v2b`，零 `bind_init`，3 种子 × 5 架构）

初版 `br-recall-v2-4101` 暴露了快衰减 LM 初始化（$\alpha \approx 0.83$/token）+ 过早引入稀疏 50% RESET 导致的梯度裁剪停滞（GDN `0.000`）；经协议 §6 修订为 `recall_v2b`（仍**零 `bind_init`**、标准 Softmax、严格 25/25/25/25 四格 RESET，仅修正课程节奏、长程衰减初始化 $\alpha \approx 0.995$ 与输出门偏置）后，四个递推架构全部 cleanly 收敛：

| 架构 (3 种子均值) | `L=4096` OOD (ord / rew / RESET) | 压力曲线 AUC (`m=0..384`) | `m=128` 联合 (`d=1 / 32 / 96`) |
|---|---:|---:|---:|
| **Full GDN** | **99.7% / 99.7% / 99.8%** | **0.6133 ± 0.0379** | **99.7% / 66.3% / 17.1%** |
| **DeltaNet** | 99.7% / 99.7% / 97.4% | 0.5489 ± 0.0331 | 99.6% / 58.7% / 6.8% |
| **Add** | 99.2% / 83.2% / 76.6% | 0.3411 ± 0.0217 | 12.2% / 38.0% / 48.1% |
| **Gated Add** | 91.0% / 90.8% / 96.2% | 0.1624 ± 0.0238 | 12.5% / 4.8% / 5.2% |
| **Standard Softmax** | 5.2% / 4.7% / 20.4% | 0.0000 ± 0.0000 | 0.0% / 0.0% / 0.0% |

![recall_v2b OOD 网格、压力曲线与键多样性控制](docs/figures/br_fig5_recall_v2b_mechanisms.png)

### 3.5 125M E0–E3 系统效率画像（A100-SXM4-80GB）

![125M 逻辑缓存、Prefill 缩放与 128 步解码对比](docs/figures/br_fig6_sys125m_scaling.png)

![125M E0-E3 四档优化与主机/显存瓶颈拆解](docs/figures/br_fig7_sys125m_tiers.png)

---

## 四、数据资产、许可证与仓库结构

所有外部语料与分词器均固定至公开免鉴权 Hugging Face revision（见 [`docs/protocol-br.md`](docs/protocol-br.md) §2、§4），原始数据与模型权重不入库：
- **Tokenizer**: `TinyLlama/TinyLlama_v1.1` (`ff3c701f...`, Apache-2.0)
- **预训练语料**: `HuggingFaceFW/fineweb-edu` (`sample/10BT`, `87f09149...`, ODC-By)
- **外评集**: `Salesforce/wikitext` (`b08601e0...`, CC-BY-SA-3.0 / GFDL)、`EleutherAI/lambada_openai` (`900124bf...`, MIT)、`emozilla/pg19` (`d2f3c93e...`, Apache-2.0)、`allenai/qasper` (`fdc9d821...`, CC-BY-4.0)

**目录说明：**
- `gdnlab/`：核心算法、算子、模型、训练、评测与 125M 系统画像源码
- `scripts/`：数据处理、检索构造、云端作业入口、[`export_br_results.py`](scripts/export_br_results.py)、[`replay_br.py`](scripts/replay_br.py)、[`figures_br.py`](scripts/figures_br.py)
- `configs/`：冻结的 1K/2K 与 4K/8K 检索配方及全部评测目标清单
- `results/br/`：B-R 全部精简汇总表与压缩逐文档/逐对复算数组（696 KB）；`results/` 根目录保留前期 30M TinyStories / 绑定初始化历史归档对照
- `tests/`：170 项离线单元测试（含 FP64 梯度、SWA 边界、流式去重、100% oracle 回放、Triton 解释器与模拟 CUDA Graph 校验）
- `docs/`：[`report.pdf`](docs/report.pdf) / [`report.tex`](docs/report.tex)、[`protocol-br.md`](docs/protocol-br.md)、[`figures/`](docs/figures/)

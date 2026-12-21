# 从逐例预测到图表

以下命令在仓库根目录运行。`python -m scripts.example --seed 29 --writes 128 --sample 39` 只需 Python 3.11+ 标准库。它重建输入并显示**已记录**的模型回答。所有数值分析基于 Python 3.13 与 NumPy 2.4.4，绘图另用 Matplotlib 3.11.2。没有训练或推理调用。

```bash
python -m scripts.replay                       # 在临时目录复算，比较 43 个 CSV/JSON 文件
python -m scripts.replay --figures outputs/figures
python -m scripts.figures                      # 也可直接从已提交表格重绘 docs/figures
```

## 文件地图

| 入口 | 单位与用途 |
|---|---|
| [raw/](raw/) · [runs.csv](runs.csv) | 19 批成功运行：2 批短预实验、1 批开发、4 批正式训练、9 批合成评测、2 批 LM 复评、1 批性能。含请求、实际设备、Python/软件栈、超时、提交 ID 及源文件摘要。失败经过见[复现实录](../docs/reproduce.md#试跑和失败记录)。 |
| [operators.json](operators.json) · [gpu_checks.csv](gpu_checks.csv) | 独立的 FP64 数学验证及 FP32 适配测试；另列 CUDA 内核、整网缓存的相对 L2 误差。CPU 算子报告用 `python -m scripts.check_ops --adapter` 生成，独立于 43 张结果表。 |
| [shortcuts.csv](shortcuts.csv) | 纯规则、开发集。`first` 记第一次写入，`last_value` 只记末值，`ignore_reset` 按键查末值但忽略 RESET，`dictionary` 为标签校验。 |
| [training.csv](training.csv) · [learning.csv](learning.csv) · [training_summary.csv](training_summary.csv) | 逐模型终点、228 个中间/最终验证点、跨种子聚合。`bind` 是正式合成，`nobind` 是初始化对照，`lm` 是 TinyStories；`allocated/reserved` 单位字节。合成验证列为 64 对开发样本的联合正确率。`update_seconds` 是自首次更新至该步的计时总和，含数据和早期编译，不含中途验证、建模与保存。 |
| [answers.json.gz](answers.json.gz) · [recall.csv](recall.csv) · [recall_summary.csv](recall_summary.csv) | 主网格每题预测，5 组 × 3 种子 × 36 条件 = 540 行，聚合后 180 行。`samples` 指一个种子的样本对数。另见同格式的[无绑定初始化实验](nobind/)。 |
| [primary.json](primary.json) · [contrasts.csv](contrasts.csv) · [paired_effects.csv](paired_effects.csv) | 冻结主比较、各条件 2×2 联合成功率效应、各条件 GDN−Delta 分解。`gdn_only/delta_only` 指只该模型两问都答对的观测次数，跨种子相加。 |
| [diagnostics.json.gz](diagnostics.json.gz) · [pressure.csv](pressure.csv) · [pressure_summary.csv](pressure_summary.csv) · [pressure_contrasts.csv](pressure_contrasts.csv) · [pressure_effects.csv](pressure_effects.csv) | 压力测试：8/32 初始键，总长 2048，0/32/128/384 条额外写入。每组 128 对；`writes=0` 与主网格对应条件的 **15,360 个预测**逐一相同（15 模型 × 2 档 × 128 对 × 4 路）。[去绑定复核](nobind/pressure_summary.csv)独立通过同样的对照。 |
| [diversity.json.gz](diversity.json.gz) · [去绑定预测](nobind/diversity.json.gz) · [diversity.csv](diversity.csv) · [diversity_summary.csv](diversity_summary.csv) · [diversity_effects.csv](diversity_effects.csv) | [键多样性复核](../docs/diversity.md)。每个原始文件只存新增 8 档，每个模型另复用 3 档 `diagnostics`，共 30 × 11 = 330 行。`group` 标记初始化，`writes` 是追加写入次数，`tail_keys` 是不同无关键数。配对差为 `to` 减 `from`，按同 ID 同种子比较联合成功，`gained` / `lost` 为由错转对 / 由对转错的总组数。 |
| [pressure_accounting.csv](pressure_accounting.csv) | 两种初始化、五组、所有压力条件的原始计数分解。逐组满足 `joint = control_b − lost_b + gained_b − b_correct_a_wrong`。`lost_b` 是本模型对照 B 正确、改写 B 错误的次数；`gained_b` 为相反情况；末项指改写后 B 对而 A 错。 |
| [gates.csv](gates.csv) · [interventions.csv](interventions.csv) | 上述压缩包还含逐头门值与推理开关答案。开发集；`disabled=none/decay/delta` 表示原模型、固定 α=1、去掉定向修正。层从 1 起。`survival` 是从 B 最后一次值写入**之后**到查询结束的 α 连乘，再对样本与头取均值，不包含定向修正和残差通路。 |
| [patches.json.gz](patches.json.gz) · [patching.csv](patching.csv) · [transfers.csv](transfers.csv) | 探索性开发样本，交换一处门值。世界顺序为 RESET/噪声，问题顺序为 A/B。严格双向翻转的定义见[干预说明](../docs/followup.md)。 |
| [factors.json.gz](factors.json.gz) · [factorial.csv](factorial.csv) · [factor_transfers.csv](factor_transfers.csv) | 第二批开发样本，第一层 α、β、K、V 全因子交换。`a`、`b`、`k`、`v` 表示交换相应量；`natural` 不交换。两个输出表的指标与上一批相同；另见[去绑定逐方向结果](nobind/factorial.csv)和[严格翻转](nobind/factor_transfers.csv)。 |
| [shared_transfers.csv](shared_transfers.csv) | 同一个种子、同一个开发 ID，且两种初始化在未干预时两个世界的 B 均正确。`bind_success` 与 `nobind_success` 各自要求干预后两个 B 均精确翻转，两个 A 仍正确。`both`、`bind_only`、`nobind_only` 为两者都成功或仅一侧成功的次数。 |
| [lm_contrasts.csv](lm_contrasts.csv) · [boundary.csv](boundary.csv) · [boundary_gates.csv](boundary_gates.csv) | 末步 NLL/PPL 的种子配对差；另有探索性[故事边界](../docs/boundary.md)分组。`change` 相对同参数自然推理；`all` 是按 token 汇总，非各区间等权平均。 |
| [speed.csv](speed.csv) · [原始计时](raw/speed-a01.json.gz) | 16 档算子 + 48 档整网。首次调用、同步墙钟和 CUDA events 两轮各 50 个样本、P50/P95、PyTorch 峰值和前缀缓存。ms 与 bytes。 |

## 对齐、分母与统计单位

- `answers.json.gz` 解压为 JSON 对象。键为 `架构-训练种子`，值按 [`evaluation_grid()`](../gdnlab/probes.py) 的固定顺序排列，每个条件内的行号是样本 ID。普通与 RESET 行为 `[目标A, 目标B, 预测A, 预测B]`；改写行另追加 `[前一旧值A, 对照预测A, 对照预测B]`。`UNKNOWN=3`，ID 0–511 全词表 argmax。这里的 token 是离散符号，不代表十进制数字的文本分词。
- `diagnostics.json.gz` 的 `pressure` 按 [`pressure_grid()`](../gdnlab/stress.py) 排列，`interventions` 的四个条件见 [`DEV`](../scripts/diagnose.py)。每个查询都是独立新前缀；四路共享历史与标签关系，**不是四个统计样本**。
- 比率均为 0–1，小数差乘 100 得百分点；`*_sd` 为种子间样本标准差（分母 2）。分母为 0 时比率留空，不能读作零。`harm_count/harm_eligible` 即对照 B 正确但改写后答错的次数 / 对照 B 正确次数。`pair_*` 把分母限制到 Delta 与 GDN 均答对对照 B，`all5_*` 则取五组交集；`*_pooled` 是三种子先加分子分母再相除，不是三种子比率均值。
- 对每个样本、每个种子的联合指示值，记四种递推为 $A,GA,D,GD$。`delta_main` 为 $[(GD-GA)+(D-A)]/2$，`decay_main` 为 $[(GD-D)+(GA-A)]/2$，`interaction` 为 $(GD-D)-(GA-A)$。Softmax 不是该因子设计的一格。`sample_low/high` 是固定三种子、同步按样本 ID 有放回抽取 10,000 次后的 2.5% 与 97.5% 分位（随机种子 2301），不估计重新训练的变异。重用同一 ID 的不同条件不能合并成更多独立样本。
- `raw/*.json.gz` 内含 `manifest`（原件字节数、SHA-256）及 `records`（原始 JSON/JSONL 文本）。权重仅留摘要。合成预测拆出为上面的紧凑数组，评测耗时另存 `evaluation_s`。[`scripts.measurements`](../scripts/measurements.py) 用重评分结果重建 99 份原始预测 JSON，连同字段顺序及换行逐份对照原始摘要。重新训练时不同浮点舍入和计时自然会变化，这个检查针对**存档重放**。

直接读出原始每步损失，不依赖 Torch：

```python
import gzip, json
with gzip.open("results/raw/lm-17.json.gz") as f:
    record = json.load(f)["records"]
steps = [json.loads(row) for row in record["gated_delta-17.jsonl"].splitlines()]
print(len(steps), steps[-1]["loss"])  # 最后训练批次；验证 NLL 在 events.jsonl
```

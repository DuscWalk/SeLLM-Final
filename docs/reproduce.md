# 复现指南

在仓库根目录运行。**只想复核数据时，用第一节即可。** 脚本将预先计算的预测称为 replay，将真正向 Modal 发请求的操作显式标为 `--execute`。这两件事的成本不同。

## 1. 离线核查

记录和图表已入库。完整复算在 Linux x86-64、CPython 3.13 上验证，依赖 NumPy 和 Matplotlib。样例展示只需 Python 3.11+ 标准库。

```bash
python -m scripts.example --reset
python -m scripts.example --seed 29 --writes 128 --sample 39
python -m scripts.example --seed 29 --writes 128 --sample 9
python -m scripts.example --seed 29 --writes 128 --sample 39 --no-bind-init
python -m scripts.example --seed 29 --writes 128 --sample 39 --tail-keys 8

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m scripts.replay --figures outputs/figures
```

`scripts.replay` 用临时目录重建结果，不读取原表作为计算输入。它核对 99 份合成预测文件的原始字节摘要、9 个末步语言模型的重评 NLL、39 次训练的步号和吞吐、历史采样分母、两套分析口径及 64 档计时，最后比较 43 份派生文件。`--figures` 才会另外写图。详见[结果字典](../results/README.md)。

可选严格模式：`python -m scripts.replay --history --streams` 重建历史 Python 源码摘要，并逐批重新生成合成训练流。`--history` 需要完整的原始 Git 历史，下载 ZIP 或浅克隆时省略。第 3 节处理完文本后可再加 `--stories data/stories` 重放三种子 LM 的打乱顺序和训练标签。重放只读 token，不会读入模型。

## 2. 算子和整套测试

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.check_ops --adapter --output outputs/operators.json
TRITON_INTERPRET=1 python -m scripts.check_kernel
python -m scripts.check_kernel
```

完整环境含 PyTorch 2.11.0、Triton 3.6.0、fla-core 0.6.2，安装体积远大于纯分析环境。默认 PyTorch 轮子实际 CUDA 后缀见 [runs.csv](../results/runs.csv)。`check_ops` 是数学张量的数值与梯度核对；`--adapter` 将 FLA 的递推参考和加法 mock 接入；Triton 两个命令分别是 CPU 解释器和面向 SM80/90 的离线编译。测试使用虚拟参数形状、固定 logits、模拟计时和远端调用替身。**这些命令不在本地训练或运行网络，也不申请云资源。** GPU 真正的数值交叉检查和固定批次过拟合由第 4 节 `pilot` 负责。

## 3. 语料和论文

```bash
python -m scripts.prepare_stories --download
cmp data/stories/manifest.json configs/stories.json
# 已有原始文件时，用下面一行替代 --download
# python -m scripts.prepare_stories --source /path/to/TinyStories
python -m scripts.replay --stories data/stories
```

初次安装外的联网环节：从固定版本下载 `TinyStoriesV2-GPT4-{train,valid}.txt`（约 2.25 GB），tiktoken 首次加载 GPT-2 合并表也可能联网。`--source` 指向同时包含这两个文件的目录。原文件与编码结果有[双重 SHA-256](../configs/stories.json)，切分、EOS 和去重详见[数据处理](implementation.md#数据)。

论文阅读与训练独立。`python scripts/papers.py` 下载 [8 篇固定版本](../papers/README.md)并校验；`--check` 仅查已有副本，`--text` 提取按页文本，需要 Poppler。仓库不分发论文全文、词表缓存或语料。

## 4. 云端从零重训

已发布结果不需要重新支付算力费。下面是一套**离线演练**；默认只打印请求计划及参数量，不联系 Modal。生产实验采用每次单容器、单卡，启用硬件检查和每次调用超时。两个独立任务可在不同工作区运行，但检查点、输入和对应评测必须在同一个工作区；使用各自可写的独立实验卷，勿复用他人的数据目录。LM 的 `upload` 只需一次。新工作区如已有同名目录，请改用新的 `--id` 并同步修改 `--source`。默认卷名在 [`scripts/cloud.py`](../scripts/cloud.py) 中声明。

```bash
# 只生成计划：下列所有命令都省略了 --execute
python -m scripts.cloud pilot --task recall --id pilot-a02 --gpu A100-40GB --seconds 600
python -m scripts.cloud learn --task recall --id learn-a01 --gpu A100-80GB --steps 512 --validation-every 128 --seconds 660
python -m scripts.cloud train --task recall --id recall-123 --gpu A100-80GB --seconds 1400
python -m scripts.cloud test --task recall --id test-123 --source recall-123 --gpu A100-80GB --seconds 1100
python -m scripts.cloud diagnose --task recall --id diag-123 --source recall-123 --gpu A100-80GB --seconds 1000
python -m scripts.cloud train --task recall --id nobind-123 --no-bind-init --gpu A100-80GB --seconds 1400
python -m scripts.cloud test --task recall --id test-nobind --source nobind-123 --no-bind-init --gpu A100-80GB --seconds 1100
python -m scripts.cloud patch --task recall --id patch-123 --source recall-123 --archs gated_delta --gpu A100-80GB --seconds 360
python -m scripts.cloud factor --task recall --id factor-123 --source recall-123 --archs gated_delta --gpu A100-80GB --seconds 420

# 探索性复核：两项都用原无绑定检查点，不重训
python -m scripts.cloud factor --task recall --id factor-nobind --source nobind-123 --no-bind-init --gpu A100-80GB --seconds 360 --archs gated_delta
python -m scripts.cloud diagnose --task recall --id diagnose-nobind --source nobind-123 --no-bind-init --gpu A100-80GB --seconds 600

# 键多样性：每种初始化另测 8 档，其他 3 档从上面的 diagnose 结果复用
python -m scripts.cloud diversity --task recall --id keys-bind --source recall-123 --gpu A100-80GB --seconds 720
python -m scripts.cloud diversity --task recall --id keys-nobind --source nobind-123 --gpu A100-80GB --seconds 720 --no-bind-init

python -m scripts.cloud upload --id stories-v1
python -m scripts.cloud pilot --task lm --id pilot-b02 --gpu A100-80GB --seconds 600
python -m scripts.cloud train --task lm --id lm-17 --gpu A100-80GB --seeds 17 --seconds 2100
python -m scripts.cloud train --task lm --id lm-29-43 --gpu A100-80GB --seeds 29 43 --seconds 3600
python -m scripts.cloud boundary --task lm --id boundary-17 --source lm-17 --gpu A100-80GB --seeds 17 --seconds 420
python -m scripts.cloud boundary --task lm --id boundary-29-43 --source lm-29-43 --gpu A100-80GB --seeds 29 43 --seconds 600
python -m scripts.cloud speed --task lm --id speed-a01 --gpu A100-80GB --seeds 17 --seconds 1200
```

### 实际发起任务

1. 安装完整依赖，按 [Modal 认证文档](https://modal.com/docs/guide)配置自己的工作区。在每次付费运行前检查 `modal profile current`、`modal billing rates`、`modal billing summary`、`modal app list`、`modal container list` 和剩余额度。不要把凭据写进仓库。
2. 对已审阅计划的 **GPU 命令逐条**追加 `--execute --hourly <当次总美元时价>`。总时价含所选 GPU、2 CPU 核、8 GiB 内存。`upload` / `get` 仅需追加 `--execute`，涉及远端读写与持久化存储。`--seconds` 为运行超时，`--hourly` 用于估算，不构成支付上限；启动、镜像、存储等另计。可用 `python scripts/budget.py lm --gpu-hour 2.69 --budget 5 --tps 446619 220992 221845` 查看历史费率示例，不应将示例当成现价。
3. 先验收预实验：实际型号、算子、缓存、用途匹配，损失有限，才继续。`learn` 是 512 步开发试跑；`train` 每个新配置独立从头开始。`speed` 不读取训练权重和语料。正式训练核对流摘要；`test/diagnose/patch/factor/boundary` 载入训练卷末步文件，校验参数和种子；`--source` 指训练 ID，不指评测 ID。`test` 不选最佳开发步。
4. 每批到 `artifacts/<id>/` 检查 `request.json`、`events.jsonl`、`result.json`、`files.json`。`status=ok` 后核对摘要；退出后再次检查应用、容器和账单。默认下载小记录；要备份权重可用 `python -m scripts.cloud get --id lm-17 --weights --execute`。本项目已验证 39 个正式末步文件，公开仓库只保留哈希。若网络中断，先 `get` 已完成的同名运行；若 GPU 失败，保留失败记录、调查后用新 ID 重跑。不要重用部分写入目录。

## 5. 从新实验导出同口径结果

以下假设沿用上面的 ID 和完整矩阵。命令在独立目录操作，保留已发布数据。实际重训受 GPU、库算法和随机舍入影响；不要求重训练出的权重、延迟或每个预测与旧文件完全一致。需在新一轮内部核对训练流与评测所加载的权重。`scripts.archive` 按文件白名单提取数值记录，忽略模型权重。

```bash
out=outputs/replication
python -m scripts.paired artifacts/test-123 --output "$out"
python -m scripts.paired artifacts/test-nobind --output "$out/nobind"
python -m scripts.diagnose artifacts/diag-123 --output "$out"
python -m scripts.diagnose artifacts/diagnose-nobind --output "$out/nobind"
python -m scripts.patching artifacts/patch-123 --output "$out"
python -m scripts.patching artifacts/factor-123 --factorial --output "$out"
python -m scripts.patching artifacts/factor-nobind --factorial --output "$out/nobind"
python -m scripts.diversity --root "$out" --inputs artifacts/keys-bind artifacts/keys-nobind
python -m scripts.archive --output "$out/raw" \
  artifacts/{pilot-a02,pilot-b02,learn-a01,recall-123,nobind-123,lm-17,lm-29-43} \
  artifacts/{test-123,test-nobind,diag-123,diagnose-nobind,patch-123,factor-123,factor-nobind,keys-bind,keys-nobind,speed-a01,boundary-17,boundary-29-43}
python -m scripts.measurements --root "$out" --streams --stories data/stories
python -m scripts.summary --root "$out"
python -m scripts.boundaries --root "$out"
python -m scripts.oracles --output "$out/shortcuts.csv"
python -m scripts.replay --root "$out" --figures "$out/figures"
```

## 6. 重新排版报告

随仓库提供[报告 PDF](report.pdf)和[源文件](report.tex)。以下操作在仓库根目录执行，使用第 1 节的 Python 环境。另需 XeLaTeX、`ctex`、`tikz`、`booktabs`、`fancyhdr`，以及 Noto Serif/Sans CJK SC（含粗体）、TeX Gyre Pagella/Heros、DejaVu Sans Mono 字体。中间图使用矢量 PDF，README 使用 PNG，两者由相同数据和绘图代码生成。

```bash
python -m scripts.figures --format pdf --output outputs/report/figures
xelatex -interaction=nonstopmode -halt-on-error -output-directory=outputs/report docs/report.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=outputs/report docs/report.tex
# 阅读 outputs/report/report.pdf；第二遍生成完整书签和页码
```

## 试跑和失败记录

| 事件 | 观察及处置 |
|---|---|
| 镜像准备 | 原 Modal 1.6.0 与镜像构建器不兼容，GPU 分配前退出；独立环境改为 1.7.1。 |
| H100 试跑 | 当前 FLA 对 Hopper + Triton 3.6 的 gated backward 有显式正确性保护，提前退出；[本地预检](../scripts/cloud.py)对这套组合拒绝启动递推训练。离线编译 SM90 不等于该反向路径通过。 |
| 40 GB 申请收到 80 GB | 预实验在硬件检查退出；正式计算显式请求 A100-80GB。不同批次实际有 PCIe 与 SXM4 两种设备，[运行表](../results/runs.csv)逐批标明。整网测速在同一张 SXM4 上完成。 |
| 单批过拟合与泛化 | 61 步固定批次上五组训练准确率都到 100%，但 Delta、GDN 在 32 对独立 8 键普通召回样本上均为 0%。改用随机新样本课程；开发种子 101 的主条件 64 对均通过后才冻结配置。 |
| 主条件饱和 | 保持原终点、原末步和所有种子，另报[事前冻结的诊断](freeze.md)，以及事后提出的[单位置交换与去绑定复核](followup.md)、[键多样性对照](diversity.md)与[故事边界检验](boundary.md)。合成和 LM 在不同工作区并行；不根据对方结果改变超参。 |

以上失败未作为零分或零延迟混入汇总。公开数值档案只含成功批次。具体验证设置和测量边界见[实现说明](implementation.md)。

`tests/test_reproduction.py` 离线逐条解析第 4 节的演练命令，比较历史请求和计划参数，排除代码版本与源文件摘要（由 `--history` 另验）。`client_elapsed_s` 是客户端观察的调用时间，`worker_s` 是远端记录的工作时间；两者的起止点和时钟不同。历史客户端曾把前者写作 `billed_window_upper_s`，这个名称会误导：一次复核时客户端为 87.5 秒而远端为 127.5 秒。计费与额度以平台账单为准，性能指标使用同一设备侧计时。

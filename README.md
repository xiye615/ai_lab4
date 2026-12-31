# Multi30k 德译英：相近参数量与调参对比

在 Multi30k 原始德英划分上训练四个模型：无注意力 GRU（R0）、手写 Post-LN Transformer（T0）、加性注意力 GRU（R1）和 Pre-LN Transformer（T1）。最终报告采用验证集选出的学习率 0.001、dropout 0.2 配置；报告中统一评估 R0、T0、R1 与 T1。原始数据、模型权重、缓存和逐句预测只在本地保留，不进入提交包。

代码仓库：<https://github.com/xiye615/ai_lab4>。课程 ZIP 只包含 `report.pdf`、`README.md`、`requirements.txt` 和 `code/`，自评与图表源文件不在压缩包内。

## 最终结果

R0、T0、R1、T1 的参数量分别为 3.719M、3.664M、4.131M、3.665M。种子 42 的完整测试集贪心结果：

| 模型 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore |
|---|---:|---:|---:|---:|---:|
| R0 | 56.83 | 40.87 | 23.50 | 0.5313 | 0.7693 |
| T0 | 67.83 | 55.44 | 37.90 | 0.6707 | 0.8475 |
| R1 | 66.66 | 53.24 | 35.30 | 0.6427 | 0.8267 |
| T1 | 69.39 | 56.73 | 38.90 | 0.6757 | 0.8529 |

默认配置的完整测试 BLEU-4 为 R0 23.05、T0 38.49。调参提高了 R0，但 T0 的验证集小幅领先没有在各项测试指标上一致迁移；Pre-LN 变体 T1 相对 T0 的测试 BLEU-4 提高 1.00，且参数量几乎相同。详见 `report.pdf`。本提交没有运行种子 43、44 复跑。

## 环境

Windows 11，Python 3.10.11，PyTorch 1.13.1+cpu，FP32，单模型 4 个计算线程。依赖见 `requirements.txt`。报告由 XeLaTeX 编译，需要 Fandol 与 TeX Gyre Termes 字体；`deliver.py` 会优先直接引用本地字体文件，避免 Windows fontconfig 按名称查找时阻塞。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

## 数据与预检

```powershell
.venv/Scripts/python code/data.py
.venv/Scripts/python code/check.py
```

`data.py` 使用固定版本下载 29,000 / 1,014 / 1,000 条原始划分，保留重复记录，只用训练集拟合 4,000 项联合 BPE。`check.py` 在 32 对训练句上检查 R0/T0 的过拟合与逐句复现，以及四种模型的源端补齐不变性和前缀因果性。

## 训练

从项目根目录运行，单个训练会从最后一轮完整检查点恢复；已经早停或达到轮数上限时直接返回。模型按完整验证集 BLEU-4 选最佳检查点，最多 30 轮，连续 5 轮无改善早停。

```powershell
# A：学习率 0.001，dropout 0.1
.venv/Scripts/python -u code/train.py --model R0 --name R0_default
.venv/Scripts/python -u code/train.py --model T0 --name T0_default

# B：学习率 0.0005，dropout 0.1
.venv/Scripts/python -u code/train.py --model R0 --name R0_lr0.0005_drop0.1_s42 --lr 0.0005 --dropout 0.1
.venv/Scripts/python -u code/train.py --model T0 --name T0_lr0.0005_drop0.1_s42 --lr 0.0005 --dropout 0.1

# C：学习率 0.001，dropout 0.2（两模型最终入选）
.venv/Scripts/python -u code/train.py --model R0 --name R0_lr0.001_drop0.2_s42 --lr 0.001 --dropout 0.2
.venv/Scripts/python -u code/train.py --model T0 --name T0_lr0.001_drop0.2_s42 --lr 0.001 --dropout 0.2

# 已完成的补充 R0 D 组；T0 D 组未完成，不用于选模
.venv/Scripts/python -u code/train.py --model R0 --name R0_lr0.0005_drop0.2_s42 --lr 0.0005 --dropout 0.2

# 注意力消融；T1 若完整训练完成可同样运行
.venv/Scripts/python -u code/train.py --model R1 --name R1_lr0.001_drop0.2_s42 --lr 0.001 --dropout 0.2
.venv/Scripts/python -u code/train.py --model T1 --name T1_lr0.001_drop0.2_s42 --lr 0.001 --dropout 0.2
```

完整自动化入口为 `code/suite.py`：训练两组基线的 A/B/C 配置和 R1/T1，随后冻结、评估、生成报告；不执行额外种子复跑。已有的同配置运行会从检查点恢复。

## 冻结、统一测试与报告

`freeze.py` 只在完整结束的配置中按验证 BLEU-4 选优，并写入 `runs/selection.json`。最终模型先在验证集比较贪心、束宽 4 且长度惩罚为 0 或 0.6，再在完整 1,000 句测试集生成贪心与验证集选定策略的预测；`--greedy-only` 为最终主表计算指定 BERTScore，避免重复评分数倍束搜索文本。

```powershell
.venv/Scripts/python code/freeze.py
.venv/Scripts/python code/evaluate.py R0_lr0.001_drop0.2_s42 T0_lr0.001_drop0.2_s42 R1_lr0.001_drop0.2_s42
.venv/Scripts/python code/evaluate.py --bert --greedy-only R0_lr0.001_drop0.2_s42 T0_lr0.001_drop0.2_s42 R1_lr0.001_drop0.2_s42
.venv/Scripts/python code/freeze.py
.venv/Scripts/python code/report.py
.venv/Scripts/python code/self_check.py
.venv/Scripts/python code/deliver.py
```

`report.py` 生成最终训练曲线、分桶统计、极端译例、R1 注意力热力图和 `report/report.tex`。`deliver.py` 检查模板导言区与章节顺序、按课程模板编译至多 8 页（含参考文献），并生成课程 ZIP。只有完整训练且已有完整贪心测试分数的变体会进入 `selection.json`。

## 目录与产物

- `code/data.py`：原始数据审计与训练集 BPE。
- `code/models.py` / `train.py`：四种模型、训练循环、验证选模与早停。
- `code/evaluate.py`：验证集解码选择与完整测试评价。
- `code/figures.py` / `report.py`：最终图表、分析与报告。
- `code/freeze.py` / `suite.py`：冻结与完整流程入口。
- `code/self_check.py` / `deliver.py`：自评、编译、验收与打包。
- `runs/`：本地训练日志、权重、预测与指标，按 `.gitignore` 不提交。

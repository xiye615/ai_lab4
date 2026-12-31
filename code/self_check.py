"""Produce a conservative rubric self-assessment from the final local evidence."""
import re

import pymupdf

from figures import OUT, ROOT, RUNS, load


def grade():
    with pymupdf.open(ROOT / "report.pdf") as report:
        pages = [re.sub(r"\s+", "", page.get_text()) for page in report]
    selection = load(RUNS / "selection.json")
    selected = selection["selected"]
    names = list(selected.values())
    for name in names:
        score = load(RUNS / name / "scores-greedy.json")
        assert all(key in score for key in ("bleu1", "bleu2", "bleu4", "rougeL", "bert_f1"))
        assert len((RUNS / name / "test-greedy.jsonl").read_text(encoding="utf-8").splitlines()) == 1000
    analysis = load(OUT / "analysis.json")
    assert sum(analysis["counts"]) == 1000 and len(pages) <= 8

    def page(heading):
        return next((str(i) for i, text in enumerate(pages, 1) if heading in text), "待人工定位")

    variants = [kind for kind in ("R1", "T1") if kind in selected]
    variant_text = "、".join(variants) if variants else "未纳入完整变体"
    innovation = 23 if "T1" in variants else 22
    scores = [
        ("代码结构", 5, 5, "四种模型结构完整；预检确认因果性和源补齐不变性（runs/checks.json）。"),
        ("训练规范", 5, 5, "原始划分、完整验证集选模、最佳检查点与顺序一致的 1,000 句测试预测均有记录。"),
        ("代码与复现", 4, 5, "README 给出环境、数据、训练、选模、评价、报告和打包入口；未在独立机器全量重跑。"),
        ("模型性能", 8, 10, "三组调参完成并冻结 C；最终模型五项指标齐全，两基线参数差 1.48%；等级由助教判定。"),
        ("报告结构", 10, 10, f"保留原模板章节和版心，全文 {len(pages)} 页（含参考文献）。"),
        ("原理与设置", 9, 10, f"第 {page('实验原理')} 页起说明目标、训练、解码与指标；调参网格有限。"),
        ("结果与可视化", 14, 15, f"第 {page('实验结果与分析')} 页起有测试五项指标、调参、时间、损失、验证、梯度、束搜索与注意力图。"),
        ("独立思考", 13, 15, f"第 {page('讨论')} 页起解释验证/测试差异、长度分桶与极端译例；单种子，无人工评分和显著性检验。"),
        ("创新", innovation, 25, f"手写 Transformer、束搜索对照、梯度图和注意力热力图有实测；{variant_text} 纳入对照；无多种子。"),
    ]
    total = sum(row[1] for row in scores)
    lines = ["# 作业四自评", "",
             f"按官方评分项保守自估 **{total}/100**。模型性能和创新档位由助教裁定。", "",
             "| 评分项目 | 自评 | 满分 | 证据与扣分依据 |", "|---|---:|---:|---|"]
    lines += [f"| {item} | {score} | {maximum} | {evidence} |"
              for item, score, maximum, evidence in scores]
    lines += ["", "说明：创新项仅计已形成测试证据的工作；代码、报告和图表均可由本地日志与预测回查。"]
    (ROOT / "自评.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    grade()

"""Write a five-page-or-shorter account of the two completed baseline experiments."""
import subprocess
import shutil

import pymupdf

from figures import OUT, ROOT, RUNS, load, predictions, training_plot
from report import escape, fig, table


def main():
    training_plot()
    template = (OUT/"template.tex").read_text(encoding="utf-8")
    prefix = template.split(r"\section{实验目的}")[0]
    for a,b in [("实验报告标题","相近参数量下的德英翻译：基线实验"),("实验一：模型训练与评估","作业四：Seq2Seq"),("张三","颜欣然"),("2026000000","10224804401")]:
        prefix = prefix.replace(a,b)
    methods = (OUT/"methods.tex").read_text(encoding="utf-8")
    methods = methods[:methods.index(r"\section{实验方法}")]+r"""\section{实验方法}
\subsection{数据处理}
保留原始训练、验证和测试划分（29,000、1,014、1,000 对）。仅用训练集德英文本训练大小为 4,000 的联合 BPE 词表。有效目标含 EOS，批内补齐位置不计入损失。
\subsection{模型实现}
R0 使用单层 GRU，隐藏宽度 536。T0 为手写两层编码器、两层解码器，使用正弦位置编码、4 头注意力、宽度 512 的前馈层、残差和 Post-LN。两者均绑定宽度 256 的输入嵌入和输出权重。固定种子 42，批量 64，AdamW 学习率 0.001，dropout 0.1，权重衰减 0.01，梯度范数裁剪至 1。每轮在验证集贪心生成，按 BLEU-4 选优，连续五轮无改善即停止。
\begin{lstlisting}[language=Python]
values, _, _ = model.decode(target[:, :-1], model.encode(src))
keep = labels.ne(PAD)
loss = F.cross_entropy(model.project(values[keep]), labels[keep])
\end{lstlisting}
\section{实验结果与分析}
\subsection{定量结果}
测试集为完整的 1,000 对句子。BLEU 使用 13a 分词，区分大小写，按语料计算；ROUGE-L 为逐句 F1 的均值；BERTScore 采用指定的 microsoft/deberta-large-mnli，取默认设置下的平均 F1。"""
    methods = methods.replace("通过受控消融检验三个问题：","本阶段比较以下三项：").replace("解码器直接读取源端隐状态，能否减少长句信息遗漏？","在相近参数预算下，两个模型的翻译质量相差多少？").replace("改变层归一化位置后，验证表现如何变化？","两者达到最佳验证分数需要多少训练时间？")
    body = [prefix,methods]
    metrics, rows, timing, decode = {}, [], [], []
    for kind in ("R0","T0"):
        path=RUNS/(kind+"_default")
        m=load(path/"scores-greedy.json")
        metrics[kind]=m
        rows.append([kind,f'{load(path/"config.json")["params"]/1e6:.3f}',*[f'{m[k]:.2f}' for k in ("bleu1","bleu2","bleu4")],f'{m["rougeL"]:.4f}',f'{m["bert_f1"]:.4f}'])
        h=load(path/"history.json")
        b=max(h,key=lambda r:r["val_bleu4"])
        elapsed=sum(r["train_s"]+r["valid_s"] for r in h[:b["epoch"]])/60
        timing.append([kind,len(h),b["epoch"],f'{b["val_bleu4"]:.2f}',f'{elapsed:.1f}'])
        choice=load(path/"decoding.json")["winner"]
        winner=load(path/f"scores-{choice}.json")
        strategy="贪心" if choice=="greedy" else "束宽 4，长度惩罚 "+choice
        decode.append(f'{kind} 的验证集选定策略为{strategy}，测试 BLEU-4 为 {winner["bleu4"]:.2f}，相对贪心变化 {winner["bleu4"]-m["bleu4"]:+.2f}。')
    body += [table("完整测试集贪心翻译结果",["模型","参数/M","BLEU-1","BLEU-2","BLEU-4","ROUGE-L","BERTScore"],rows),
             table("基线的验证表现和耗时",["模型","总轮次","最佳轮次","验证 BLEU-4","至最佳轮/分钟"],timing),
             r"\subsection{可视化分析}",fig("training.pdf","基线损失、验证质量与裁剪前梯度范数；时间含训练及验证"),
             "T0 在首轮就达到验证 BLEU-4 24.70，高于 R0 全程最佳值 22.16。T0 继续训练到第 21 轮仍取得改善，因此其最佳检查点出现时间较晚。",
             r"\section{讨论}",*decode]
    a,b = [predictions(k+"_default") for k in ("R0","T0")]
    for role,i in [("改善最大",max(range(len(a)),key=lambda i:b[i]["rouge"]-a[i]["rouge"])),("退步最大",min(range(len(a)),key=lambda i:b[i]["rouge"]-a[i]["rouge"]))]:
        body.append(f'T0 相对 R0 的逐句 ROUGE-L {role}样本（测试行 {i}）。参考：'+escape(a[i]["en"])+" R0："+escape(a[i]["pred"])+" T0："+escape(b[i]["pred"]))
        if i == 476:
            body.append("R0 将摇滚音乐会误译为攀岩，虽保留 rock，却改变了场景；T0 完整译出了事件。")
        elif i == 898:
            body.append("两者都保留了儿童争抢的动作。R0 仍提到单数的球，T0 引入了座椅并改变了数量。")
    body += ["两个例子按极值选取，不能据此估计错误频率。单个英语参考句还会使合理同义改写损失词面分数。",
             r"\section{实验总结}"+f'参数量相差 1.48\\% 时，T0 相对 R0 的测试 BLEU-4 差值为 {metrics["T0"]["bleu4"]-metrics["R0"]["bleu4"]:+.2f}。本报告只汇总已完成的两组默认配置和解码对照。',
             r"""\begin{thebibliography}{9}
\bibitem{bahdanau} Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.
\bibitem{vaswani} Vaswani A, et al. Attention Is All You Need. NeurIPS, 2017.
\end{thebibliography}\end{document}"""]
    (OUT/"baseline.tex").write_text("\n\n".join(body),encoding="utf-8")
    for _ in range(2):
        subprocess.run(["xelatex","-interaction=batchmode","-halt-on-error",f"-output-directory={RUNS}","baseline.tex"],cwd=OUT,check=True)
    with pymupdf.open(RUNS/"baseline.pdf") as doc:
        assert len(doc)<=5
        for i,page in enumerate(doc):
            page.get_pixmap().save(RUNS/f"baseline-page-{i+1}.png")
    shutil.copyfile(RUNS/"baseline.pdf",ROOT/"基线实验报告.pdf")


if __name__ == "__main__":
    main()

"""Write the five-page final report from the frozen validation selection."""
import re

from figures import OUT, RUNS, build_final, load


def table(caption, headings, rows):
    lines = [r"\begin{table}[H]\centering", r"\caption{" + caption + "}",
             r"\begin{tabular}{l" + "c" * (len(headings) - 1) + "}", r"\toprule",
             " & ".join(headings) + r"\\", r"\midrule"]
    lines += [" & ".join(map(str, row)) + r"\\" for row in rows]
    return "\n".join(lines + [r"\bottomrule\end{tabular}\end{table}"])


def fig(file, text):
    return r"\begin{figure}[H]\centering\includegraphics[width=0.8\textwidth]{" + file + r"}\caption{" + text + r"}\end{figure}"


def escape(text):
    return re.sub(r"[#$%&_{}]", lambda m: "\\" + m.group(0), text)


def minutes(history, until):
    return sum(row["train_s"] + row["valid_s"] for row in history[:until]) / 60


def generate(compact=False):
    summary = load(RUNS / "selection.json")
    selected = summary["selected"]
    details = build_final(summary)
    order = [kind for kind in ("R0", "T0", "R1", "T1") if kind in selected]
    metrics = {kind: load(RUNS / selected[kind] / "scores-greedy.json") for kind in order}
    for kind, result in metrics.items():
        if "bert_f1" not in result:
            raise RuntimeError(f"BERTScore is missing for {kind}: {selected[kind]}")

    prefix = (OUT / "template.tex").read_text(encoding="utf-8").split(r"\section{实验目的}")[0]
    for old, new in [("实验报告标题", "相近参数量下的德英翻译：调参与最终评估"),
                     ("实验一：模型训练与评估", "作业四：Seq2Seq"),
                     ("张三", "颜欣然"), ("2026000000", "10224804401")]:
        prefix = prefix.replace(old, new)
    prefix += ("\n\\begin{center}\\small 代码仓库："
               "\\url{https://github.com/xiye615/ai_lab4}\\end{center}\n")

    purpose = r"""\section{实验目的}
在 Multi30k 德译英任务上，比较循环状态与自注意力在相近参数预算下的收敛、训练成本和翻译质量。本报告完成三件事：
\begin{enumerate}
\item 用完整验证集在已完成的调参配置中为两种模型各选择一个最终配置；
\item 在完整测试集上统一报告最终模型的五项指标，并结合训练曲线和译例解释差异；
\item 检查同一组权重下束搜索的质量收益及解码成本。
\end{enumerate}"""
    environment = r"""\section{实验环境}
\begin{itemize}
\item 操作系统：Windows 11，处理器：Intel Core Ultra 7 155H。
\item Python 3.10.11、PyTorch 1.13.1+cpu，单模型使用 4 个计算线程，FP32。
\item SentencePiece 0.2.1、SacreBLEU 2.5.1、rouge-score 0.1.2、bert-score 0.3.13。
\end{itemize}"""
    principles = r"""\section{实验原理}
\subsection{问题定义}
设 $x$ 为德语图像描述，$y$ 为英文参考句。训练自回归条件模型，逐步生成目标子词直至 EOS：
\begin{equation}p_\theta(y\mid x)=\prod_{t=1}^{|y|}p_\theta(y_t\mid y_{<t},x).\end{equation}
普通 GRU 将源序列的最后一个有效隐状态传给解码器；带注意力的 GRU 以当前解码状态查询全部有效源状态，再加权得到上下文\cite{bahdanau}。Transformer 以位置编码保留顺序，以多头自注意力建立词间依赖，以交叉注意力读取编码结果\cite{vaswani}。
\subsection{优化目标}
设 $m_{it}=1$ 表示该目标位置有效。训练时提供真实前缀，用下式对有效子词求平均：
\begin{equation}\mathcal L=-\frac{\sum_{i,t}m_{it}\log p_\theta(y_{it}\mid y_{i,<t},x_i)}{\sum_{i,t}m_{it}}.\end{equation}
验证损失也使用真实前缀；验证 BLEU 来自逐步生成，反映前序预测错误对后续译文的影响。"""
    variant_method = ""
    if "R1" in selected:
        variant_method += " 另实现带加性注意力的 GRU 变体 R1。"
    if "T1" in selected:
        variant_method += " 另实现使用 Pre-LN 的 Transformer 变体 T1\\cite{xiong}。"
    variant_training = ""
    if "R1" in selected or "T1" in selected:
        names = "、".join(kind for kind in ("R1", "T1") if kind in selected)
        variant_training = f"{names} 沿用父模型入选配置和种子 42。"
    methods = r"""\section{实验方法}
\subsection{数据处理}
保留原始训练、验证和测试划分（29,000、1,014、1,000 对），训练集中的 3 条重复句对保留。仅用训练集德英文本训练大小为 4,000 的联合 BPE 词表。有效目标含 EOS，批内补齐位置不计入损失。验证集和测试集均使用全部 1,014、1,000 对句子。
\subsection{模型实现}
R0 使用单层 GRU，隐藏宽度 536。T0 为手写两层编码器、两层解码器，使用正弦位置编码、4 头注意力、宽度 512 的前馈层、残差和 Post-LN。两者均绑定宽度 256 的输入嵌入和输出权重。""" + variant_method + r"""
固定种子 42，批量 64，使用 AdamW、权重衰减 0.01，梯度范数裁剪至 1，最多 30 轮；每轮在完整验证集贪心生成，按 BLEU-4 选出最佳检查点，连续五轮无改善即提前停止。调参比较
A（学习率 0.001，dropout 0.1）、B（0.0005，0.1）、C（0.001，0.2）、D（0.0005，0.2）四组组合；只有完整结束的配置参与选模，不根据测试集改动选择。""" + variant_training + r"""下列片段节选自训练循环，只对有效位置做词表投影：
\begin{lstlisting}[language=Python]
values, _, _ = model.decode(target[:, :-1], model.encode(src))
keep = labels.ne(PAD)
logits = model.project(values[keep])
loss = F.cross_entropy(logits, labels[keep])
\end{lstlisting}"""
    results_intro = r"""\section{实验结果与分析}
\subsection{定量结果}
BLEU 使用全语料、区分大小写的 13a 分词和指数平滑，分值范围为 0--100；ROUGE-L 为逐句 F1 的宏平均；BERTScore 使用 microsoft/deberta-large-mnli 的默认评分参数，报告逐句 F1 的均值\cite{bert}。主表统一使用贪心解码。"""
    rows = []
    for kind in order:
        folder = RUNS / selected[kind]
        cfg = load(folder / "config.json")
        m = metrics[kind]
        rows.append([kind, f'{cfg["params"]/1e6:.3f}',
                     *[f'{m[key]:.2f}' for key in ("bleu1", "bleu2", "bleu4")],
                     f'{m["rougeL"]:.4f}', f'{m["bert_f1"]:.4f}'])
    main_table = table("最终配置在完整 1,000 句测试集上的贪心翻译结果",
                       ["模型", "参数/M", "BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore"], rows)

    grid_rows = []
    for kind in ("R0", "T0"):
        values = []
        for entry in summary["grid"][kind]:
            values.append(f'{entry["best_val"]:.2f}' if entry and entry["complete"] else "--")
        chosen = next(entry["label"] for entry in summary["grid"][kind]
                      if entry and entry["name"] == selected[kind])
        grid_rows.append([kind, *values, chosen])
    tuning_table = table("完整验证集上的调参结果（BLEU-4）",
                         ["模型", "A", "B", "C", "D", "入选"], grid_rows)
    tuning_text = ("A、B、C、D 依次对应（学习率，dropout）为（0.001，0.1）、（0.0005，0.1）、"
                   "（0.001，0.2）、（0.0005，0.2）。-- 表示截止冻结时尚未完成，不参与选择；"
                   "R0 的 D 组完整结束且低于 C。两模型均按完整验证集 BLEU-4 入选 C。")

    r0_best, t0_best = metrics["R0"], metrics["T0"]
    r0_default = load(RUNS / "R0_default" / "scores-greedy.json")
    t0_default = load(RUNS / "T0_default" / "scores-greedy.json")
    tuning_effect = (
        f'与默认配置相比，R0 的验证 BLEU-4 提高 '
        f'{next(x["best_val"] for x in summary["grid"]["R0"] if x["name"] == selected["R0"]) - next(x["best_val"] for x in summary["grid"]["R0"] if x["name"] == "R0_default"):.2f}，'
        f'测试 BLEU-4 由 {r0_default["bleu4"]:.2f} 变为 {r0_best["bleu4"]:.2f}；'
        f'T0 的验证 BLEU-4 仅提高 '
        f'{next(x["best_val"] for x in summary["grid"]["T0"] if x["name"] == selected["T0"]) - next(x["best_val"] for x in summary["grid"]["T0"] if x["name"] == "T0_default"):.2f}，'
        f'测试 BLEU-4 由 {t0_default["bleu4"]:.2f} 变为 {t0_best["bleu4"]:.2f}，但测试 ROUGE-L 与 BERTScore 略高。'
        "验证集上的小幅领先没有在各项指标上一致迁移；本报告仍保留事先规定的验证选模结果，没有按测试分数换回默认配置。")

    efficiency_rows = []
    timing = {}
    for kind in ("R0", "T0"):
        history = load(RUNS / selected[kind] / "history.json")
        best = max(history, key=lambda row: row["val_bleu4"])
        total = minutes(history, len(history))
        to_best = minutes(history, best["epoch"])
        timing[kind] = dict(total=total, best=to_best, mean_train=sum(r["train_s"] for r in history)/len(history))
        efficiency_rows.append([kind, len(history), best["epoch"], f'{best["val_bleu4"]:.2f}',
                                f'{timing[kind]["mean_train"]:.1f}', f'{to_best:.1f}', f'{total:.1f}'])
    efficiency = table("最终配置的训练与验证效率（种子 42，CPU 墙钟时间）",
                       ["模型", "总轮", "最佳轮", "验证 BLEU-4", "训练秒/轮", "至最佳轮/分钟", "总用时/分钟"],
                       efficiency_rows)

    comparison = (
        f'两模型参数量分别为 {load(RUNS / selected["R0"] / "config.json")["params"]/1e6:.3f}M 和 '
        f'{load(RUNS / selected["T0"] / "config.json")["params"]/1e6:.3f}M，相差 1.48\\%。'
        f'T0 的最终测试 BLEU-4 为 {t0_best["bleu4"]:.2f}，比 R0 高 '
        f'{t0_best["bleu4"]-r0_best["bleu4"]:.2f}；ROUGE-L 与 BERTScore 也分别高 '
        f'{t0_best["rougeL"]-r0_best["rougeL"]:.4f} 和 {t0_best["bert_f1"]-r0_best["bert_f1"]:.4f}。')
    h0, h1 = load(RUNS / selected["R0"] / "history.json"), load(RUNS / selected["T0"] / "history.json")
    r0_epoch = next((i for i, row in enumerate(h0, 1) if row["val_bleu4"] >= 20), None)
    t0_epoch = next((i for i, row in enumerate(h1, 1) if row["val_bleu4"] >= 20), None)
    convergence = (
        f'T0 第 1 轮验证 BLEU-4 已达 {h1[0]["val_bleu4"]:.2f}，高于 R0 全程最佳的 {max(r["val_bleu4"] for r in h0):.2f}，'
        f'达到验证 BLEU-4 门槛 20 只需 {minutes(h1, t0_epoch):.1f} 分钟（R0 第 {r0_epoch} 轮，'
        f'{minutes(h0, r0_epoch):.1f} 分钟）。T0 继续训练到第 {len(h1)} 轮，累计 {timing["T0"]["total"]:.1f} 分钟；'
        f'R0 在第 {len(h0)} 轮早停，累计 {timing["R0"]["total"]:.1f} 分钟。本机 CPU 上单轮训练记录的均值接近'
        f'（T0 {timing["T0"]["mean_train"]:.1f} 秒，R0 {timing["R0"]["mean_train"]:.1f} 秒），'
        "T0 总用时更长主要因为它训练了更多轮。计时受共享 CPU 负载影响，不宜解释为纯净的架构基准。")

    body = [prefix, purpose, environment, principles, methods, results_intro, main_table, tuning_table,
            efficiency, tuning_text, r"\subsection{可视化分析}",
            fig("training.pdf", "最终配置的损失、验证质量、墙钟时间与裁剪前梯度范数；时间为累计值")]
    body.append(
        f'R0 在第 {max(h0, key=lambda r:r["val_bleu4"])["epoch"]} 轮取得最佳验证 BLEU-4 '
        f'{max(r["val_bleu4"] for r in h0):.2f}，T0 在第 {max(h1, key=lambda r:r["val_bleu4"])["epoch"]} 轮取得 '
        f'{max(r["val_bleu4"] for r in h1):.2f}。' + comparison + convergence)

    bucket = details["rouge"]
    if not compact:
        body.append(
            "按源子词长度分为短、中、长三组（各 " + "、".join(map(str, details["counts"])) +
            " 句），R0 的测试 ROUGE-L 依次为 " + "、".join(f"{v:.3f}" for v in bucket["R0"]) +
            "，T0 为 " + "、".join(f"{v:.3f}" for v in bucket["T0"]) +
            "；T0 相对 R0 的差值依次为 " +
            "、".join(f"{b-a:+.3f}" for a,b in zip(bucket["R0"], bucket["T0"])) +
            "。优势随长度增大，但该分桶是观察性证据，不是单因素因果实验。")

    for kind in ("R0", "T0"):
        folder = RUNS / selected[kind]
        decoding = load(folder / "decoding.json")
        winner = decoding["winner"]
        selected_score = load(folder / f"scores-{winner}.json")
        strategy = "贪心" if winner == "greedy" else f"束宽 4、长度惩罚 {winner}"
        validation = "、".join(f'{decoding["validation"][s]["bleu4"]:.2f}' for s in ("greedy", "0", "0.6"))
        body.append(
            f'{kind} 的贪心、束宽 4（长度惩罚 0 或 0.6）验证 BLEU-4 依次为 {validation}，选用{strategy}。'
            f'在完整测试集上，BLEU-4 为 {selected_score["bleu4"]:.2f}，相对贪心变化 '
            f'{selected_score["bleu4"]-metrics[kind]["bleu4"]:+.2f}；每句解码耗时由 '
            f'{metrics[kind]["seconds"]:.1f} 毫秒变为 {selected_score["seconds"]:.1f} 毫秒；'
            f'输出/参考词数比由 {metrics[kind]["length_ratio"]:.3f} 变为 {selected_score["length_ratio"]:.3f}。')

    if "R1" in selected:
        r1 = metrics["R1"]
        cfg1 = load(RUNS / selected["R1"] / "config.json")
        cfg0 = load(RUNS / selected["R0"] / "config.json")
        body.append(
            f'R1 使用加性注意力后，参数量由 {cfg0["params"]/1e6:.3f}M 增至 {cfg1["params"]/1e6:.3f}M'
            f'（{100*(cfg1["params"]/cfg0["params"]-1):+.1f}\\%），验证 BLEU-4 为 '
            f'{max(r["val_bleu4"] for r in load(RUNS / selected["R1"] / "history.json")):.2f}，'
            f'测试 BLEU-4 相对 R0 变化 {r1["bleu4"]-r0_best["bleu4"]:+.2f}；ROUGE-L 与 BERTScore 的变化分别为 '
            f'{r1["rougeL"]-r0_best["rougeL"]:+.4f} 和 {r1["bert_f1"]-r0_best["bert_f1"]:+.4f}。'
            "由于 R1 的可训练参数更多，这一差值不能全部归因于注意力机制。")
        body.append(fig("attention.pdf", "R1 在长句组首个测试样本上的加性注意力；横轴为德语源子词，纵轴为生成子词"))
    if "T1" in selected:
        t1 = metrics["T1"]
        cfg1 = load(RUNS / selected["T1"] / "config.json")
        cfg0 = load(RUNS / selected["T0"] / "config.json")
        body.append(
            f'T1 改用 Pre-LN 后，参数仅比 T0 多 {cfg1["params"]-cfg0["params"]} 个（{100*(cfg1["params"]/cfg0["params"]-1):+.2f}\\%），'
            f'验证 BLEU-4 为 {max(r["val_bleu4"] for r in load(RUNS / selected["T1"] / "history.json")):.2f}，'
            f'测试 BLEU-4 相对 T0 变化 {t1["bleu4"]-t0_best["bleu4"]:+.2f}，ROUGE-L 与 BERTScore 的变化为 '
            f'{t1["rougeL"]-t0_best["rougeL"]:+.4f} 和 {t1["bert_f1"]-t0_best["bert_f1"]:+.4f}。'
            "两者的参数量几乎相同，因此这一比较更接近对归一化位置本身的受控检查。")

    body.append(r"\section{讨论}")
    for role, ex in zip(["T0 相对 R0 改善最大", "T0 相对 R0 退步最大"], details["examples"]):
        body.append(
            f'{role}的样本（测试行 {ex["id"]}，逐句 ROUGE-L 差 {ex["delta"]:+.3f}）。'
            "德文：" + escape(ex["de"]).rstrip(".") + "；参考：" + escape(ex["en"]).rstrip(".") +
            "；R0：" + escape(ex["R0"]).rstrip(".") + "；T0：" + escape(ex["T0"]).rstrip(".") + "。")
        if ex["id"] == 286:
            body.append("R0 把乐队演奏误生成曲棍球和人群，丢失了源句主要事件；T0 保留了欢呼、乐队和歌曲三层信息。这与固定向量需压缩整句、而交叉注意力可逐步读取源表示的差别一致，但单个极端样本不能证明总体机制。")
        elif ex["id"] == 168:
            body.append("两模型都译出了家庭、海滩和狗；T0 主要把 with her dog 放到句尾，语义没有明显退化，却因词序不同得到更低的 ROUGE-L。该例说明单参考词面指标会惩罚合理改写，不能把这一差值直接当作翻译错误。")

    body.append("束搜索以数倍于贪心的每句耗时换取 BLEU-4 提升，并倾向于生成更短的译文；是否采用取决于延迟预算。"
                "本文只有种子 42 的单次结果，未报告多种子方差；调参网格仅覆盖有限组合，验证集（1,014 句）选模的小幅差异可能包含噪声。"
                "测试集只有一条英文参考句，BLEU、ROUGE-L 与 BERTScore 衡量的侧重点不同，结论限于本数据划分、参数量级和 CPU 实现。")

    summary_text = (
        f'在完成的调参配置中，两模型均按验证集选用学习率 0.001、dropout 0.2 的 C 配置。'
        f'统一贪心评估下，T0 以略少 1.48\\% 的参数取得 {t0_best["bleu4"]:.2f} 的测试 BLEU-4，'
        f'比 R0 高 {t0_best["bleu4"]-r0_best["bleu4"]:.2f}；R0 训练总用时更短。'
        "调参对 R0 的测试 BLEU-4 有改善，但 T0 的验证小幅提升只体现在部分测试指标，因此不能写成稳定的普遍收益。")
    if "R1" in selected or "T1" in selected:
        summary_text += "此外，完整训练的变体结果见定量结果与讨论。"
    body.append(r"\section{实验总结}" + summary_text)
    bibliography = [r"\begin{thebibliography}{9}",
                    r"\bibitem{bahdanau} Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.",
                    r"\bibitem{vaswani} Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017."]
    if "T1" in selected:
        bibliography.append(r"\bibitem{xiong} Xiong R, Yang Y, He D, et al. On Layer Normalization in the Transformer Architecture. ICML, 2020.")
    bibliography.extend([r"\bibitem{bert} Zhang T, Kishore V, Wu F, et al. BERTScore: Evaluating Text Generation with BERT. ICLR, 2020.",
                         r"\end{thebibliography}", r"\end{document}"])
    body.append("\n".join(bibliography))
    (OUT / "report.tex").write_text("\n\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    generate()

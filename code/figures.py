"""Build the final training, error-analysis and attention exhibits."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import BOS, DATA, ROOT, collate, encode, read, tokenizer
from models import Translator
from train import greedy

RUNS = ROOT / "runs"
OUT = ROOT / "report"
COLORS = {"R0":"#37577d", "T0":"#ae542f", "R1":"#22795d", "T1":"#734681"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predictions(name):
    path = RUNS / name / "test-greedy.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == list(range(1000))
    return rows


def training_plot(names=None):
    names = names or {"R0": "R0_default", "T0": "T0_default"}
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.6), layout="constrained")
    for kind in ("R0", "T0"):
        if kind not in names:
            continue
        history = load(RUNS / names[kind] / "history.json")
        epoch = [r["epoch"] for r in history]
        minutes = np.cumsum([r["train_s"] + r["valid_s"] for r in history]) / 60
        for key, style in (("train_nll", "-"), ("val_nll", "--")):
            axes[0, 0].plot(epoch, [r[key] for r in history], style, color=COLORS[kind],
                            label=f"{kind} {key[:3]}")
        bleu = [r["val_bleu4"] for r in history]
        axes[0, 1].plot(epoch, bleu, color=COLORS[kind], label=kind)
        axes[1, 0].plot(minutes, bleu, color=COLORS[kind], label=kind)
        grads = np.concatenate([load(RUNS / names[kind] / f"gradient-{i}.json") for i in epoch])
        end = len(grads) // 50 * 50
        axes[1, 1].plot(np.arange(50, end + 1, 50), grads[:end].reshape(-1, 50).mean(1),
                        color=COLORS[kind], label=kind)
    for ax, (x, y) in zip(axes.flat, [("Epoch", "NLL / target token"),
                                      ("Epoch", "Validation BLEU-4"),
                                      ("Elapsed minutes", "Validation BLEU-4"),
                                      ("Update", "Gradient norm (50-step mean)")]):
        ax.set(xlabel=x, ylabel=y)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(OUT / "training.pdf")
    plt.close(fig)


def analysis(selection):
    selected = selection["selected"]
    r0, t0 = predictions(selected["R0"]), predictions(selected["T0"])
    a, b = load(DATA / "audit.json")["source_length_tertiles"]
    bins = [[i for i, r in enumerate(r0) if low < r["source_length"] <= high]
            for low, high in [(-1, a), (a, b), (b, float("inf"))]]
    differences = np.array([v["rouge"] - u["rouge"] for u, v in zip(r0, t0)])
    ids = [int(differences.argmax()), int(differences.argmin())]
    grouped = {}
    for kind, name in selected.items():
        rows = predictions(name)
        grouped[kind] = [float(np.mean([rows[i]["rouge"] for i in indices])) for indices in bins]
    examples = [dict(id=i, de=r0[i]["de"], en=r0[i]["en"], R0=r0[i]["pred"], T0=t0[i]["pred"],
                     delta=float(differences[i])) for i in ids]
    details = dict(thresholds=[a, b], counts=list(map(len, bins)), rouge=grouped, examples=examples)
    (OUT / "analysis.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    return details


def attention_plot(selection):
    selected = selection["selected"]
    if "R1" not in selected:
        return
    name = selected["R1"]
    r0, r1 = predictions(selected["R0"]), predictions(name)
    a, b = load(DATA / "audit.json")["source_length_tertiles"]
    long_ids = [i for i, r in enumerate(r0) if r["source_length"] > b]
    sample_id = long_ids[0]
    cfg = load(RUNS / name / "config.json")
    model = Translator("R1", cfg["dropout"], cfg["width"]).eval()
    model.load_state_dict(torch.load(RUNS / name / "best.pt", map_location="cpu"))
    sp = tokenizer()
    src, _ = collate(encode([read("test")[sample_id]], sp))
    with torch.inference_mode():
        pred = greedy(model, src)[0]
        target = torch.tensor([[BOS] + pred])
        _, _, weight = model.decode(target, model.encode(src))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    im = ax.imshow(weight[0].numpy(), aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(src.size(1)), sp.id_to_piece(src[0].tolist()), rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(target.size(1)), sp.id_to_piece(pred) + ["</s>"], fontsize=7)
    ax.set(xlabel="German source", ylabel="English prediction",
           title=f"R1 additive attention | test #{sample_id}")
    fig.colorbar(im, ax=ax, label="Attention probability")
    fig.savefig(OUT / "attention.pdf")
    plt.close(fig)


def build_final(selection):
    training_plot(selection["selected"])
    details = analysis(selection)
    attention_plot(selection)
    return details

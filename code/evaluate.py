"""Select search settings on validation, then score frozen models on the test set."""
import argparse
import json
import os
import time

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU
from torch.utils.data import DataLoader

from data import BOS, EOS, PAD, ROOT, DATA, collate, encode, read, tokenizer
from models import Translator
from train import greedy


@torch.inference_mode()
def beam(model, src, alpha, width=4):
    memory, mask, hidden = model.encode(src)
    batch = src.size(0)
    device = src.device
    memory = memory.repeat_interleave(width, 0)
    mask = mask.repeat_interleave(width, 0)
    if hidden is not None:
        hidden = hidden.repeat_interleave(width, 1)
    prefix = src.new_full((batch, width, 1), BOS)
    score = torch.full((batch, width), -float("inf"), device=device)
    score[:, 0] = 0
    lengths = torch.zeros_like(score)
    finished = torch.zeros_like(score, dtype=torch.bool)
    limit = 2 * (src.ne(PAD).sum(1)-1) + 10
    rows = torch.arange(batch, device=device)[:, None]
    for step in range(int(limit.max())):
        tokens = prefix.flatten(0, 1)
        x, hidden, _ = model.decode(tokens[:, -1:] if model.recurrent else tokens,
                                    (memory, mask, hidden))
        lp = model.project(x[:, -1]).log_softmax(-1).reshape(batch, width, -1)
        lp[:, :, [PAD, BOS]] = -float("inf")
        eos = lp[:, :, EOS].masked_fill(finished, 0)
        lp.masked_fill_((finished | (step+1 >= limit[:, None])).unsqueeze(-1), -float("inf"))
        lp[:, :, EOS] = eos
        raw = score.unsqueeze(-1) + lp
        new_len = lengths + (~finished).float()
        norm = raw / ((5 + new_len.unsqueeze(-1))/6).pow(alpha)
        indices = norm.flatten(1).topk(width).indices
        parent, token = indices // lp.size(-1), indices % lp.size(-1)
        score = raw[rows, parent, token]
        lengths = new_len[rows, parent]
        finished = finished[rows, parent] | token.eq(EOS)
        prefix = torch.cat((prefix[rows, parent], token.unsqueeze(-1)), 2)
        if hidden is not None:
            hidden = hidden.index_select(1, (rows*width + parent).flatten())
        if finished.all():
            break
    return [row[:row.index(EOS)] for row in prefix[:, 0, 1:].tolist()]


@torch.inference_mode()
def predict(model, rows, sp, device, strategy):
    loader = DataLoader(encode(rows, sp), batch_size=32, collate_fn=collate)
    result = []
    start = time.perf_counter()
    for src, _ in loader:
        src = src.to(device)
        tokens = greedy(model, src) if strategy == "greedy" else beam(model, src, float(strategy))
        result.extend(sp.decode(tokens))
    assert len(result) == len(rows)
    return result, time.perf_counter() - start


def evaluate(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Translator(config["model"], config["dropout"], config["width"]).to(device)
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device))
    model.eval()
    sp = tokenizer()
    rows = read("val")
    choices = {}
    # Repeated seeds estimate greedy test variability. Search ablations use seed 42.
    strategies = ("greedy", "0", "0.6") if config["seed"] == 42 else ("greedy",)
    for strategy in strategies:
        preds, elapsed = predict(model, rows, sp, device, strategy)
        choices[strategy] = dict(bleu4=BLEU().corpus_score(preds, [[r["en"] for r in rows]]).score,
                                 seconds=elapsed)
    winner = max(choices, key=lambda key: choices[key]["bleu4"])
    (folder / "decoding.json").write_text(json.dumps(dict(validation=choices, winner=winner), indent=2))
    rows = read("test")
    refs = [r["en"] for r in rows]
    for strategy in dict.fromkeys(("greedy", winner)):
        preds, elapsed = predict(model, rows, sp, device, strategy)
        scorer = RougeScorer(["rougeL"], use_stemmer=False)
        scores = [scorer.score(r,p)["rougeL"].fmeasure for r,p in zip(refs,preds)]
        with (folder / f"test-{strategy}.jsonl").open("w", encoding="utf-8") as f:
            for i, (row, pred, rouge) in enumerate(zip(rows, preds, scores)):
                f.write(json.dumps(dict(id=i, **row, pred=pred, rouge=rouge,
                                        source_length=len(sp.encode(row["de"]))))+"\n")
        summary = dict(rougeL=float(np.mean(scores)), seconds=elapsed,
                       length_ratio=sum(len(s.split()) for s in preds)/sum(len(s.split()) for s in refs))
        for n in (1,2,4):
            metric = BLEU(max_ngram_order=n)
            summary[f"bleu{n}"] = metric.corpus_score(preds,[refs]).score
            summary[f"signature{n}"] = str(metric.get_signature()) + f"|order:{n}"
        (folder / f"scores-{strategy}.json").write_text(json.dumps(summary, indent=2))


def bert(names, greedy_only=False):
    if (DATA / "hub").exists():
        os.environ["HF_HUB_CACHE"] = str(DATA / "hub")
        os.environ["TRANSFORMERS_CACHE"] = str(DATA / "hub")
        os.environ["HF_HUB_OFFLINE"] = "1"
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="microsoft/deberta-large-mnli", lang="en")
    for name in names:
        folder = ROOT / "runs" / name
        for file in folder.glob("test-*.jsonl"):
            if greedy_only and file.name != "test-greedy.jsonl":
                continue
            rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
            _, _, f1 = scorer.score([r["pred"] for r in rows], [r["en"] for r in rows],
                                    batch_size=8, verbose=True)
            path = folder / file.name.replace("test-", "scores-").replace(".jsonl", ".json")
            scores = json.loads(path.read_text())
            scores.update(bert_f1=f1.mean().item(), bert_config=scorer.hash)
            path.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--bert", action="store_true")
    parser.add_argument("--greedy-only", action="store_true",
                        help="score only greedy predictions; beam remains a BLEU/ROUGE comparison")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.bert:
        bert(args.names, args.greedy_only)
    else:
        for name in args.names:
            evaluate(name)

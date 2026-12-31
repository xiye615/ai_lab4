import argparse
import json
import random
import time
from pathlib import Path

import torch
from filelock import FileLock
from sacrebleu.metrics import BLEU
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import BOS, EOS, PAD, ROOT, collate, encode, read, tokenizer
from models import Translator


@torch.inference_mode()
def greedy(model, src):
    memory, mask, hidden = model.encode(src)
    prefix = src.new_full((len(src), 1), BOS)
    limit = 2 * (src.ne(PAD).sum(1) - 1) + 10
    done = torch.zeros_like(limit, dtype=torch.bool)
    for step in range(int(limit.max())):
        inputs = prefix[:, -1:] if model.recurrent else prefix
        values, hidden, _ = model.decode(inputs, (memory, mask, hidden))
        logits = model.project(values[:, -1])
        logits[:, [BOS, PAD]] = -float("inf")
        token = logits.argmax(-1).masked_fill(done | (step + 1 >= limit), EOS)
        prefix = torch.cat((prefix, token[:, None]), dim=1)
        done |= token.eq(EOS)
        if done.all():
            break
    result = []
    for row in prefix[:, 1:].tolist():
        result.append(row[:row.index(EOS)] if EOS in row else row)
    return result


def run_epoch(model, loader, device, optimizer=None, sp=None):
    model.train(optimizer is not None)
    loss_sum = count = 0
    predictions, gradients = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for src, target in loader:
            src, target = src.to(device), target.to(device)
            labels = target[:, 1:]
            # Project only real target positions, reducing CPU cost without changing NLL.
            values, _, _ = model.decode(target[:, :-1], model.encode(src))
            keep = labels.ne(PAD)
            logits = model.project(values[keep])
            loss = F.cross_entropy(logits, labels[keep])
            n = logits.size(0)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                optimizer.step()
            elif sp is not None:
                predictions.extend(sp.decode(greedy(model, src)))
            loss_sum += loss.item() * n
            count += n
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return loss_sum / count, elapsed, count / elapsed, predictions, gradients


def save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = tokenizer()
    train_data = encode(read("train"), sp)
    val_rows = read("val")
    val = DataLoader(encode(val_rows, sp), batch_size=args.batch, collate_fn=collate)
    model = Translator(args.model, args.dropout, args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    folder = ROOT / "runs" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), params=sum(p.numel() for p in model.parameters()),
                  torch_version=str(torch.__version__), device=str(device))
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Use a new run name for a different configuration")
    config_path.write_text(json.dumps(config, indent=2))
    history, best, best_epoch = [], -1, 0
    if (folder / "latest.pt").exists():
        state = torch.load(folder / "latest.pt", map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"])
    for epoch in range(len(history)+1, args.epochs+1):
        if history and len(history) - best_epoch >= 5:
            break
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                            generator=generator, collate_fn=collate)
        tr, seconds, speed, _, grad = run_epoch(model, loader, device, optimizer)
        vl, vs, _, preds, _ = run_epoch(model, val, device, sp=sp)
        bleu = BLEU().corpus_score(preds, [[r["en"] for r in val_rows]]).score
        row = dict(epoch=epoch, train_nll=tr, val_nll=vl, val_bleu4=bleu,
                   train_s=seconds, valid_s=vs, tokens_s=speed, lr=args.lr, steps=len(grad))
        print(json.dumps(row), flush=True)
        history.append(row)
        if bleu > best:
            best, best_epoch = bleu, epoch
            save(folder / "best.pt", model.state_dict())
        (folder / f"gradient-{epoch}.json").write_text(json.dumps(grad))
        save(folder / "latest.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
             history=history, best=best, best_epoch=best_epoch, rng=torch.get_rng_state(),
             gpu_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
        (folder / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["R0", "R1", "T0", "T1"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    folder = ROOT / "runs" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    # A queued run may meet an already active worker for the same configuration.
    # Wait before reading checkpoints so only one trainer can update the run.
    with FileLock(str(folder / "training.lock")):
        train(args)

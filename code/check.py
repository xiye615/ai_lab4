"""Check causality, padding invariance and memorization using training rows only."""
import json
import torch
from torch.nn import functional as F

from data import EOS, PAD, ROOT, collate, encode, read, tokenizer
from models import Translator
from train import greedy


def check():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    sp = tokenizer()
    src, target = collate(encode(read("train")[:32], sp))
    report = {}
    for kind in ("R0", "T0", "R1", "T1"):
        model = Translator(kind, dropout=0)
        model.eval()
        with torch.no_grad():
            reference = model(src, target[:, :-1])
            padded = model(F.pad(src, (0, 3), value=PAD), target[:, :-1])
            torch.testing.assert_close(reference, padded, atol=2e-5, rtol=2e-5)
            changed = target[:, :-1].clone()
            changed[:, 3:] = EOS
            torch.testing.assert_close(model(src, changed)[:, :3], reference[:, :3])
        report[kind] = {"parameters": sum(p.numel() for p in model.parameters()),
                        "causality": True, "pad_invariance": True}
        if kind in ("R0", "T0"):
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            losses = []
            for step in range(120):
                logits = model(src, target[:, :-1])
                loss = F.cross_entropy(logits.transpose(1, 2), target[:, 1:], ignore_index=PAD)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                losses.append(loss.item())
            assert losses[-1] < losses[0] / 2
            pred = sp.decode(greedy(model, src))
            assert len(pred) == len(src)
            report[kind].update(first_loss=losses[0], last_loss=losses[-1],
                                exact=sum(a==b["en"] for a,b in zip(pred,read("train")[:32])),
                                first_translation=pred[0])
        print(kind, report[kind], flush=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check()

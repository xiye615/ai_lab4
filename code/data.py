"""Prepare the original German-English splits and a train-only joint vocabulary."""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REVISION = "4589883f3d09d4ef6361784e03f0ead219836469"
SIZES = {"train": 29000, "val": 1014, "test": 1000}
PAD, UNK, BOS, EOS = range(4)


def read(split):
    path = DATA / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == SIZES[split]
    return rows


def prepare():
    DATA.mkdir(exist_ok=True)
    audit = {"revision": REVISION, "splits": {}}
    for split in SIZES:
        path = DATA / f"{split}.jsonl"
        if not path.exists():
            url = f"https://huggingface.co/datasets/bentrevett/multi30k/resolve/{REVISION}/{path.name}"
            temp = path.with_suffix(".download")
            urllib.request.urlretrieve(url, temp)
            temp.replace(path)
        rows = read(split)
        pairs = [(row["de"], row["en"]) for row in rows]
        audit["splits"][split] = {
            "n": len(rows), "duplicates": len(rows) - len(set(pairs)),
            "empty_pairs": sum(not a.strip() or not b.strip() for a, b in pairs),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    train = read("train")
    spm.SentencePieceTrainer.train(
        sentence_iterator=(row[k] for row in train for k in ("de", "en")),
        model_prefix=str(DATA / "joint"), vocab_size=4000, model_type="bpe",
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        character_coverage=1.0, shuffle_input_sentence=False, num_threads=1,
    )
    sp = tokenizer()
    lengths = [len(sp.encode(row["de"])) for row in train]
    audit["source_length_tertiles"] = np.quantile(lengths, [1/3, 2/3]).tolist()
    print(json.dumps(audit, indent=2))
    (DATA / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def tokenizer():
    return spm.SentencePieceProcessor(model_file=str(DATA / "joint.model"))


def encode(rows, sp):
    return [(torch.tensor(sp.encode(r["de"]) + [EOS]),
             torch.tensor([BOS] + sp.encode(r["en"]) + [EOS])) for r in rows]


def collate(batch):
    return tuple(pad_sequence(x, batch_first=True, padding_value=PAD) for x in zip(*batch))


if __name__ == "__main__":
    prepare()

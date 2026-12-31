import math

import torch
from torch import nn
from torch.nn import functional as F

from data import PAD


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.output = (
            nn.Linear(width, width) for _ in range(4)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, query, memory, blocked):
        def split(x):
            return x.reshape(x.size(0), x.size(1), self.heads, -1).transpose(1, 2)
        q, k, v = split(self.query(query)), split(self.key(memory)), split(self.value(memory))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        weights = scores.masked_fill(blocked, float("-inf")).softmax(-1)
        values = (self.drop(weights) @ v).transpose(1, 2).reshape_as(query)
        return self.output(values)


class Layer(nn.Module):
    def __init__(self, width, ff, dropout, decoder, pre):
        super().__init__()
        self.pre = pre
        self.attn = Attention(width, 4, dropout)
        self.cross = Attention(width, 4, dropout) if decoder else None
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(ff, width))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3 if decoder else 2))
        self.drop = nn.Dropout(dropout)

    def residual(self, x, index, transform):
        norm = self.norm[index]
        if self.pre:
            return x + self.drop(transform(norm(x)))
        return norm(x + self.drop(transform(x)))

    def forward(self, x, blocked, memory=None, source_mask=None):
        x = self.residual(x, 0, lambda z: self.attn(z, z, blocked))
        if self.cross is not None:
            x = self.residual(x, 1, lambda z: self.cross(z, memory, source_mask))
        return self.residual(x, -1, self.ff)


class Translator(nn.Module):
    def __init__(self, kind, dropout=0.1, width=256, vocab=4000):
        super().__init__()
        self.kind = kind
        self.recurrent = kind.startswith("R")
        self.embed = nn.Embedding(vocab, width, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, std=width ** -0.5)
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.drop = nn.Dropout(dropout)
        if self.recurrent:
            hidden = round(width * 2.09 / 4) * 4
            self.encoder = nn.GRU(width, hidden, batch_first=True)
            self.decoder = nn.GRU(width, hidden, batch_first=True)
            if kind == "R1":
                self.src_key = nn.Linear(hidden, width, bias=False)
                self.tgt_query = nn.Linear(hidden, width, bias=False)
                self.energy = nn.Linear(width, 1, bias=False)
            self.readout = nn.Linear(hidden * (2 if kind == "R1" else 1), width)
        else:
            pre = kind == "T1"
            self.encoder, self.decoder = (
                nn.ModuleList(Layer(width, 2*width, dropout, dec, pre) for _ in range(2))
                for dec in (False, True)
            )
            self.enc_norm, self.dec_norm = (nn.LayerNorm(width) if pre else nn.Identity()
                                            for _ in range(2))
            pos = torch.arange(1024)[:, None]
            freq = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
            pe = torch.zeros(1024, width)
            pe[:, 0::2], pe[:, 1::2] = (pos * freq).sin(), (pos * freq).cos()
            self.register_buffer("pe", pe)

    def positioned(self, tokens):
        return self.drop(self.embed(tokens) * math.sqrt(self.embed.embedding_dim)
                         + self.pe[:tokens.size(1)])

    def encode(self, src):
        mask = src.eq(PAD)
        if self.recurrent:
            states, _ = self.encoder(self.drop(self.embed(src)))
            last = states[torch.arange(len(src), device=src.device), (~mask).sum(1)-1]
            return states, mask, last.unsqueeze(0)
        x = self.positioned(src)
        for layer in self.encoder:
            x = layer(x, mask[:, None, None])
        return self.enc_norm(x), mask, None

    def decode(self, tokens, encoded):
        memory, mask, hidden = encoded
        weights = None
        if self.recurrent:
            x, hidden = self.decoder(self.drop(self.embed(tokens)), hidden)
            if self.kind == "R1":
                q, k = self.tgt_query(x), self.src_key(memory)
                scores = self.energy((q.unsqueeze(2) + k.unsqueeze(1)).tanh()).squeeze(-1)
                weights = scores.masked_fill(mask[:, None], float("-inf")).softmax(-1)
                x = torch.cat((x, weights @ memory), dim=-1)
            x = self.readout(x)
        else:
            x = self.positioned(tokens)
            causal = torch.ones(len(x[0]), len(x[0]), dtype=torch.bool, device=x.device).triu(1)
            blocked = tokens.eq(PAD)[:, None, None] | causal
            for layer in self.decoder:
                x = layer(x, blocked, memory, mask[:, None, None])
            x = self.dec_norm(x)
        return x, hidden, weights

    def project(self, x):
        return F.linear(x, self.embed.weight, self.bias)

    def forward(self, src, target):
        return self.project(self.decode(target, self.encode(src))[0])

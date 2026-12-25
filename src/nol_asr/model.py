"""Conformer-CTC over the shared alphabet."""

import torch
from torch import nn
from torch.nn.functional import glu, scaled_dot_product_attention, silu

from .alphabet import SYMBOLS

BLANK = 0
SYMBOL_LIST = [" ", *sorted(SYMBOLS)]
_INDEX = {s: i + 1 for i, s in enumerate(SYMBOL_LIST)}


def encode(phones):
    return [_INDEX[c] for c in phones]


def collapse(frames):
    """Greedy CTC decoding of per-frame symbol ids."""
    out, last = [], BLANK
    for i in frames:
        if i != last and i != BLANK:
            out.append(SYMBOL_LIST[i - 1])
        last = i
    return " ".join("".join(out).split())


def _feed_forward(dim, dropout):
    return nn.Sequential(
        nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Dropout(dropout),
        nn.Linear(4 * dim, dim), nn.Dropout(dropout),
    )


class Block(nn.Module):
    """Conformer block. Padding is masked everywhere, so it cannot reach real frames."""

    def __init__(self, dim, heads, dropout, kernel=31):
        super().__init__()
        self.heads, self.rate = heads, dropout
        self.first, self.last = _feed_forward(dim, dropout), _feed_forward(dim, dropout)
        self.attention_norm, self.qkv, self.mix = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.conv_norm, self.widen = nn.LayerNorm(dim), nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.inner_norm, self.narrow = nn.LayerNorm(dim), nn.Linear(dim, dim)
        self.dropout, self.norm = nn.Dropout(dropout), nn.LayerNorm(dim)

    def forward(self, x, real):
        b, t, d = x.shape
        x = x + self.first(x) / 2
        q, k, v = self.qkv(self.attention_norm(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = scaled_dot_product_attention(
            q, k, v, attn_mask=real[:, None, None], dropout_p=self.rate if self.training else 0.0
        )
        x = x + self.dropout(self.mix(y.transpose(1, 2).reshape(b, t, d)))
        y = glu(self.widen(self.conv_norm(x)), -1) * real[..., None]
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.dropout(self.narrow(silu(self.inner_norm(y))))
        return self.norm(x + self.last(x) / 2)


class Recognizer(nn.Module):
    def __init__(self, dim=256, layers=16, heads=4, dropout=0.1, branch=1.0):
        """`branch` scales what every block adds to its input when training starts.

        At 1.0 only 2-4% of the last block's signal follows the audio, the suspected cause of stuck runs.
        At 0.1 it is about 42%.
        """
        super().__init__()
        c = dim // 4
        self.subsample = nn.Sequential(
            nn.Conv2d(1, c, 3, 2, 1), nn.ReLU(), nn.Conv2d(c, c, 3, 2, 1), nn.ReLU()
        )
        self.project = nn.Linear(c * 20, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.output = nn.Linear(dim, len(SYMBOL_LIST) + 1)
        with torch.no_grad():
            for b in self.blocks:
                for layer in (b.first[4], b.mix, b.narrow, b.last[4]):
                    layer.weight.mul_(branch)
                    layer.bias.mul_(branch)

    def forward(self, features, lengths, middle=False):
        """Log-probabilities and lengths. `middle` adds the same prediction from the middle block."""
        x = self.subsample(features[:, None])
        b, c, t, f = x.shape
        x = self.project(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
        lengths = (lengths + 3) // 4
        real = torch.arange(t, device=x.device)[None] < lengths[:, None]
        for n, block in enumerate(self.blocks, 1):
            x = block(x, real)
            if middle and n == (len(self.blocks) + 1) // 2:
                early = self.output(x).float().log_softmax(-1)
        out = self.output(x).float().log_softmax(-1)
        return (out, lengths, early) if middle else (out, lengths)

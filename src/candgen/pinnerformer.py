"""PinnerFormer variant for next-day within-microcategory listing retrieval."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Sequences are right padded. No valid query can attend to padding.
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


def temporal_features(seconds):
    """Periodic time and causal inter-event gaps, computed independently per prefix."""
    gap = torch.diff(seconds, dim=1, prepend=seconds[:, :1]).clamp_min(0).float().log1p()
    hour = seconds.remainder(86400).float() * (2 * math.pi / 86400)
    week = seconds.remainder(604800).float() * (2 * math.pi / 604800)
    return torch.stack([hour.sin(), hour.cos(), week.sin(), week.cos(),
                        gap / 10, gap.sin(), gap.cos(), (gap == 0).float()], dim=-1)


class PinnerFormer(nn.Module):
    """One causal query per history position, one reusable vector per listing."""
    def __init__(self, cardinalities, vector_dim=64, dim=128, layers=3, heads=4,
                 output_dim=64, max_len=128, dropout=0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("heads must divide dim")
        self.max_len = max_len
        self.geo = nn.ModuleList(nn.Embedding(size, width, padding_idx=0)
                                 for size, width in zip(cardinalities, (16, 8, 8), strict=True))
        self.event = nn.Embedding(3, 8)
        self.position = nn.Parameter(torch.randn(max_len, dim) * 0.02)
        self.project = nn.Linear(vector_dim + 33 + 16, dim)
        self.blocks = nn.Sequential(*(CausalBlock(dim, heads, dropout) for _ in range(layers)))
        self.query_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim),
                                        nn.GELU(), nn.Linear(dim, output_dim))
        self.item_head = nn.Sequential(nn.Linear(vector_dim + 33, dim), nn.GELU(),
                                       nn.Linear(dim, output_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def item_inputs(self, bank, items):
        vec = bank.vectors[items].float()
        geo = bank.codes[items]
        fields = [lookup(geo[..., i]) for i, lookup in enumerate(self.geo)]
        return torch.cat([vec * math.sqrt(vec.shape[-1]), bank.known[items].float().unsqueeze(-1),
                          *fields], dim=-1)

    def item_vectors(self, bank, items):
        return F.normalize(self.item_head(self.item_inputs(bank, items)).float(), dim=-1)

    def forward(self, bank, history, positions):
        """history is [batch, time, (item index, event kind, seconds)]."""
        ids, kind, seconds = history.unbind(-1)
        x = torch.cat([self.item_inputs(bank, ids), self.event(kind),
                       temporal_features(seconds)], dim=-1)
        hidden = self.blocks(self.project(x) + self.position[:ids.shape[1]])
        selected = hidden[torch.arange(len(ids), device=ids.device)[:, None], positions]
        return F.normalize(self.query_head(selected).float(), dim=-1)


def dense_loss(model, bank, history, positions, labels, negatives, log_expected):
    """Sampled softmax with a separate positive for every supervised prefix.

    Batches share a category. Pool one positive per sequence and uniform negatives.
    Mask the current listing and all sampled positives for this buyer. Average
    first across valid positions, then across sequences.
    """
    valid = labels >= 0
    positives = torch.where(valid, labels, labels[:, :1])
    queries = model(bank, history, positions)
    candidates = torch.cat([labels[:, 0], negatives])
    keys = model.item_vectors(bank, candidates)
    targets = model.item_vectors(bank, positives)
    scale = model.log_scale.clamp(0, math.log(100.0)).exp()
    pos = (queries * targets).sum(dim=-1) * scale - log_expected[positives]
    sims = (queries @ keys.T).float() * scale - log_expected[candidates]
    collision = (positives[:, :, None] == candidates).any(dim=1)
    anchors = history[:, :, 0].gather(1, positions.long())
    blocked = collision[:, None, :] | (anchors[:, :, None] == candidates)
    sims = sims.masked_fill(blocked, -torch.inf)
    logits = torch.cat([pos.unsqueeze(-1), sims], dim=-1)
    loss = torch.logsumexp(logits, dim=-1) - pos
    return ((loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()

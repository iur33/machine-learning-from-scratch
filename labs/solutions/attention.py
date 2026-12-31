"""单头自注意力。输入的最后两轴依次为词元、特征。"""
import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k, d_v):
        super().__init__()
        self.q = nn.Linear(d_in, d_k, bias=False)
        self.k = nn.Linear(d_in, d_k, bias=False)
        self.v = nn.Linear(d_in, d_v, bias=False)

    def forward(self, x, causal=False):
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if causal:
            t = x.size(-2)
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, -torch.inf)
        p = scores.softmax(dim=-1)
        return p @ v, p

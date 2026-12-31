"""基础版 LoRA。A、B 均采用 PyTorch 线性层的存储方向。"""
import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("rank 必须是正整数")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        w = base.weight
        self.A = nn.Parameter(w.new_empty(rank, base.in_features))
        self.B = nn.Parameter(w.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        u = F.linear(x, self.A)
        return self.base(x) + self.scale * F.linear(u, self.B)

    def effective_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)

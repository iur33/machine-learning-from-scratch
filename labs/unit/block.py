"""4.5 可复用的解码器块。无偏置、无 Dropout、输入不含填充。"""
import torch
from torch import nn
from torch.nn import functional as F
from .heads import split_heads, join_heads
from .mask import allowed, masked_attention
from .rope import rotary


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        """沿最后一轴求均方根。"""
        raise NotImplementedError("请补全 forward")


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        if heads < 1 or width % (2 * heads):
            raise ValueError("要求各头等宽，且每头有偶数个坐标")
        self.heads = heads
        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.q, self.k, self.v, self.o = [
            nn.Linear(width, width, bias=False) for _ in range(4)]
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, past=None):
        """x 是 [B,T,D]。返回输出和本层新缓存，已有键已旋转，不能再次旋转。"""
        raise NotImplementedError("请补全 forward")

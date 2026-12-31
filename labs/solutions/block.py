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
        a = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        z = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.gain.to(x.dtype)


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
        u = self.n1(x)
        q, k, v = [split_heads(f(u), self.heads) for f in (self.q, self.k, self.v)]
        offset = 0 if past is None else past[0].size(-2)
        q, k = rotary(q, offset), rotary(k, offset)
        if past is not None:
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
        valid = torch.ones(x.size(0), k.size(-2), dtype=torch.bool, device=x.device)
        y, _ = masked_attention(q, k, v, allowed(valid, x.size(1)))
        mid = x + self.o(join_heads(y))
        z = self.n2(mid)
        out = mid + self.down(F.silu(self.gate(z)) * self.up(z))
        return out, (k, v)

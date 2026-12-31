"""4.4 相邻坐标配对的旋转位置编码。"""
import torch


def rotary(x, offset=0, base=10000.0):
    """x 为 [B,H,T,d]，offset 是起始位置。返回同形、同精度张量。"""
    t, d = x.shape[-2:]
    if d % 2 or d == 0 or offset < 0 or base <= 0:
        raise ValueError("需要偶数宽度、非负位置和正底数")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    even = torch.arange(0, d, 2, device=x.device, dtype=dtype)
    inv = base ** (-even / d)
    pos = torch.arange(offset, offset + t, device=x.device)
    angle = pos[:, None].to(dtype) * inv
    c, s = angle.cos(), angle.sin()
    a, b = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    pairs = torch.stack((a*c - b*s, a*s + b*c), dim=-1)
    return pairs.flatten(-2).to(x.dtype)

"""7.5 两种边界。next_v 是重置前的后继观测对应的价值。"""
import torch


@torch.no_grad()
def advantages(r, v, next_v, terminated, truncated, gamma, lam):
    """输入除最后两个系数外均为 [B,T]。返回未标准化优势与价值回归目标。"""
    delta = r + gamma * next_v.masked_fill(terminated, 0.) - v
    cut = terminated | truncated
    out = torch.zeros_like(delta)
    carry = torch.zeros_like(r[:, 0])
    for t in reversed(range(r.size(1))):
        carry = delta[:, t] + gamma * lam * carry.masked_fill(cut[:, t], 0.)
        out[:, t] = carry
    return out, out + v

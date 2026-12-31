"""2.1 用分段线性单元表达异或，并拆开平滑门控。"""
import math
import torch


def xor(x):
    """输入 [...,2] 的浮点 0/1 值，仅用线性组合和 ReLU 返回 [...] 的异或结果。"""
    s = x.sum(-1)
    return s.relu() - 2 * (s - 1).relu()


def gelu(x):
    """用 erf 实现精确的逐元素 GELU，不用 tanh 拟合。"""
    return x * (1 + torch.erf(x / math.sqrt(2))) / 2


def swiglu(x, gate, up, down):
    """x[...,D]，gate 与 up 是 [D,F]，down 为 [F,D]。无偏置，返回 [...,D]。"""
    g = x @ gate
    v = x @ up
    return (g * g.sigmoid() * v) @ down

"""2.1 用分段线性单元表达异或，并拆开平滑门控。"""
import math
import torch


def xor(x):
    """输入 [...,2] 的浮点 0/1 值，仅用线性组合和 ReLU 返回 [...] 的异或结果。"""
    raise NotImplementedError("请补全 xor")


def gelu(x):
    """用 erf 实现精确的逐元素 GELU，不用 tanh 拟合。"""
    raise NotImplementedError("请补全 gelu")


def swiglu(x, gate, up, down):
    """x[...,D]，gate 与 up 是 [D,F]，down 为 [F,D]。无偏置，返回 [...,D]。"""
    raise NotImplementedError("请补全 swiglu")

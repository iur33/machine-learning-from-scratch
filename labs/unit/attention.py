"""4.1 手写单头自注意力。在解压目录运行 python -m labs.check attention。"""
import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k, d_v):
        super().__init__()
        # 注册 self.q、self.k、self.v 三个无偏置线性层。
        raise NotImplementedError("先写投影层，允许 d_k 与 d_v 不相等")

    def forward(self, x, causal=False):
        # x: [N, T, d_in]。返回 (输出 [N, T, d_v], 权重 [N, T, T])。
        # causal=True 时只能读自己及左侧。请手写运算，不调用封装的注意力。
        raise NotImplementedError("写出投影、匹配、掩码、归一化与聚合")

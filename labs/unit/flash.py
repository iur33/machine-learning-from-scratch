"""4.6 用普通张量复现分块归一化的数学原理。此实现不包含 GPU 内核。"""
import math
import torch


def online_attention(q, k, v, chunk):
    """最后两轴为位置、特征。无掩码。沿键位置分块，返回与朴素注意力相同的输出。"""
    raise NotImplementedError("请补全 online_attention")

"""4.6 用普通张量复现分块归一化的数学原理。此实现不包含 GPU 内核。"""
import math
import torch


def online_attention(q, k, v, chunk):
    """最后两轴为位置、特征。无掩码。沿键位置分块，返回与朴素注意力相同的输出。"""
    if chunk <= 0 or k.size(-2) == 0 or k.size(-2) != v.size(-2):
        raise ValueError("请检查分块大小和键值长度")
    m = q.new_full((*q.shape[:-1], 1), -torch.inf)
    den = torch.zeros_like(m)
    num = q.new_zeros((*q.shape[:-1], v.size(-1)))
    for kb, vb in zip(k.split(chunk, -2), v.split(chunk, -2)):
        s = q @ kb.transpose(-2, -1) / math.sqrt(q.size(-1))
        new = torch.maximum(m, s.amax(-1, keepdim=True))
        scale = (m - new).exp()
        exp = (s - new).exp()
        den = den * scale + exp.sum(-1, keepdim=True)
        num = num * scale + exp @ vb
        m = new
    return num / den

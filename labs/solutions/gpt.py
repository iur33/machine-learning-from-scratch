"""5.2 查表、反向汇总与语料级困惑度。"""
import torch
from torch.nn import functional as F


def lookup_backward(ids, grad, vocab):
    """ids 为 [B,T]，上游梯度 [B,T,D]。返回 [V,D]，重复编号累加。"""
    out = grad.new_zeros(vocab, grad.size(-1))
    return out.index_add(0, ids.flatten(), grad.flatten(0, 1))


def next_nll(logits, ids, valid):
    """无内部断点，位置对齐一次。返回有效目标的负对数似然之和与计数。"""
    keep = valid[:, 1:] & valid[:, :-1]
    y = ids[:, 1:].masked_fill(~keep, -100)
    z = logits[:, :-1].reshape(-1,logits.size(-1))
    total = F.cross_entropy(z,y.flatten(),reduction="sum",ignore_index=-100)
    return total, keep.sum()


def perplexity(batches):
    """输入多个 (总损失, 目标数)。汇总后再取指数。"""
    sums, counts = zip(*batches)
    n = sum(counts)
    if n == 0:
        raise ValueError("没有有效目标")
    return torch.exp(sum(sums)/n)

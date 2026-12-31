"""5.2 查表、反向汇总与语料级困惑度。"""
import torch
from torch.nn import functional as F


def lookup_backward(ids, grad, vocab):
    """ids 为 [B,T]，上游梯度 [B,T,D]。返回 [V,D]，重复编号累加。"""
    raise NotImplementedError("请补全 lookup_backward")


def next_nll(logits, ids, valid):
    """无内部断点，位置对齐一次。返回有效目标的负对数似然之和与计数。"""
    raise NotImplementedError("请补全 next_nll")


def perplexity(batches):
    """输入多个 (总损失, 目标数)。汇总后再取指数。"""
    raise NotImplementedError("请补全 perplexity")

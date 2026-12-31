"""8.3 每一行按优选、拒选顺序存放两条回答的总对数概率。"""
import torch
from torch.nn import functional as F


def dpo_loss(policy, reference, beta):
    """两张 [B,2] 的表，冻结参照。返回损失均值和带 beta 的逐题间隔。"""
    if policy.shape != reference.shape or policy.ndim != 2 or policy.shape[-1] != 2:
        raise ValueError("每题要有成对的回答")
    if beta <= 0:
        raise ValueError("beta 必须为正")
    relative = policy - reference.detach()
    margin = beta * (relative[:, 0] - relative[:, 1])
    return -F.logsigmoid(margin).mean(), margin.detach()

"""8.3 每一行按优选、拒选顺序存放两条回答的总对数概率。"""
import torch
from torch.nn import functional as F


def dpo_loss(policy, reference, beta):
    """两张 [B,2] 的表，冻结参照。返回损失均值和带 beta 的逐题间隔。"""
    raise NotImplementedError("请补全 dpo_loss")

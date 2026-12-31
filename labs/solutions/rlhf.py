"""8.2 使用最后一个有效位置的表示，输出一个标量偏好分。"""
import torch
from torch.nn import functional as F


def reward_head(hidden, valid, weight, bias):
    """[B,T,D]、[B,T] 布尔有效标记、[D] 和标量。返回 [B]，兼容左右填充，拒绝空行。"""
    if not valid.any(1).all():
        raise ValueError("至少有一条空回答")
    pos = torch.arange(hidden.shape[1], device=hidden.device)
    end = torch.where(valid, pos, -1).max(1).values
    row = torch.arange(len(hidden), device=hidden.device)
    last = hidden[row, end]
    return last @ weight + bias


def pair_loss(chosen, rejected):
    """同一批问题两列分数 [B]，返回选择优选回答的平均负对数似然。"""
    if chosen.shape != rejected.shape or chosen.ndim != 1:
        raise ValueError("期望两条等长的一维分数")
    return -F.logsigmoid(chosen - rejected).mean()

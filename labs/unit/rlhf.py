"""8.2 使用最后一个有效位置的表示，输出一个标量偏好分。"""
import torch
from torch.nn import functional as F


def reward_head(hidden, valid, weight, bias):
    """[B,T,D]、[B,T] 布尔有效标记、[D] 和标量。返回 [B]，兼容左右填充，拒绝空行。"""
    raise NotImplementedError("请补全 reward_head")


def pair_loss(chosen, rejected):
    """同一批问题两列分数 [B]，返回选择优选回答的平均负对数似然。"""
    raise NotImplementedError("请补全 pair_loss")

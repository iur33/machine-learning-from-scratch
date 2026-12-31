"""6.3 一次更新中仅还原一次缩放。教学用纯函数，不代替生产训练的 GradScaler。"""
import math
import torch


def unscale_clip(scaled, scale, limit):
    """scaled 为同设备浮点张量列表。还原后按全局 L2 范数裁剪。溢出返回 None，不改输入。"""
    if not scaled or not (math.isfinite(scale) and scale > 0 and
                          math.isfinite(limit) and limit > 0):
        raise ValueError("检查梯度、缩放与阈值")
    parts = [g.double() / scale for g in scaled]
    length = torch.cat([g.flatten() for g in parts]).norm()
    if not torch.isfinite(length):
        return None
    factor = limit / length if length > limit else 1.
    return [(v * factor).to(g.dtype) for v, g in zip(parts, scaled)]


def combine_means(means, counts):
    """各微批平均损失 [M] 与有效标签数 [M]，返回所有有效词元的平均损失。"""
    if means.shape != counts.shape or (counts <= 0).any():
        raise ValueError("只传入有效词元数为正的微批")
    return (means * counts).sum() / counts.sum()

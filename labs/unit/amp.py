"""6.3 一次更新中仅还原一次缩放。教学用纯函数，不代替生产训练的 GradScaler。"""
import math
import torch


def unscale_clip(scaled, scale, limit):
    """scaled 为同设备浮点张量列表。还原后按全局 L2 范数裁剪。溢出返回 None，不改输入。"""
    raise NotImplementedError("请补全 unscale_clip")


def combine_means(means, counts):
    """各微批平均损失 [M] 与有效标签数 [M]，返回所有有效词元的平均损失。"""
    raise NotImplementedError("请补全 combine_means")

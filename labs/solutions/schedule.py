"""2.4 调度计数以参数更新次数为准。"""
import math
import torch


def lr_at(step, total, warmup, peak, floor):
    """在 0..total 上线性升到 peak 后按半个余弦降到 floor。warmup=0 时从 peak 开始。"""
    if not (0<=step<=total and 0<=warmup<total and 0<=floor<=peak):
        raise ValueError("检查步数和学习率边界")
    if warmup and step<=warmup:
        return peak*step/warmup
    p = (step-warmup)/(total-warmup)
    return floor + .5*(peak-floor)*(1+math.cos(math.pi*p))


def clip(grads, limit):
    """同设备的稠密梯度列表。返回裁剪前总二范数和新列表。精确投影，不额外加 epsilon。"""
    if limit<=0 or not grads:
        raise ValueError("需要非空列表和正阈值")
    norm = sum(g.square().sum() for g in grads).sqrt()
    if not torch.isfinite(norm):
        raise ValueError("先排查非有限梯度")
    scale = limit / norm.clamp_min(limit)
    return norm,[g*scale for g in grads]


def dropout(x, keep_mask, p, training):
    """p 为丢弃率，范围 [0,1)。给定同形布尔保留图。实现训练期反向缩放与推理期恒等。"""
    if not 0<=p<1:
        raise ValueError("要求 0 <= p < 1")
    return x * keep_mask / (1-p) if training else x

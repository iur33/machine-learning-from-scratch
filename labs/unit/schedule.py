"""2.4 调度计数以参数更新次数为准。"""
import math
import torch


def lr_at(step, total, warmup, peak, floor):
    """在 0..total 上线性升到 peak 后按半个余弦降到 floor。warmup=0 时从 peak 开始。"""
    raise NotImplementedError("请补全 lr_at")


def clip(grads, limit):
    """同设备的稠密梯度列表。返回裁剪前总二范数和新列表。精确投影，不额外加 epsilon。"""
    raise NotImplementedError("请补全 clip")


def dropout(x, keep_mask, p, training):
    """p 为丢弃率，范围 [0,1)。给定同形布尔保留图。实现训练期反向缩放与推理期恒等。"""
    raise NotImplementedError("请补全 dropout")

"""6.1 以词元位置标注监督范围。输入标签尚未移位。"""
import torch
from torch.nn import functional as F


def response_loss(logits, ids, target, valid):
    """[B,T,V]、[B,T] 和两个 [B,T] 布尔掩码。返回标量及实际目标数。"""
    raise NotImplementedError("请补全 response_loss")


def sequence_logp(logits, ids, target):
    """无左填充。同一位置的 target=True 表示该词计分。每条回答返回一个对数概率和。"""
    raise NotImplementedError("请补全 sequence_logp")

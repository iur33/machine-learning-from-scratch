"""6.1 以词元位置标注监督范围。输入标签尚未移位。"""
import torch
from torch.nn import functional as F


def response_loss(logits, ids, target, valid):
    """[B,T,V]、[B,T] 和两个 [B,T] 布尔掩码。返回标量及实际目标数。"""
    keep = target[:, 1:] & valid[:, 1:] & valid[:, :-1]
    labels = ids[:, 1:].masked_fill(~keep, -100)
    count = keep.sum()
    if count.item() == 0:
        raise ValueError("这一批没有可监督的回答词元")
    score = logits[:, :-1].reshape(-1, logits.size(-1))
    loss = F.cross_entropy(score, labels.reshape(-1), ignore_index=-100, reduction="sum")
    return loss / count, count


def sequence_logp(logits, ids, target):
    """无左填充。同一位置的 target=True 表示该词计分。每条回答返回一个对数概率和。"""
    score = logits[:, :-1].log_softmax(-1)
    index = ids[:, 1:, None]
    token_logp = score.gather(-1, index).squeeze(-1)
    return token_logp.masked_fill(~target[:, 1:], 0.0).sum(-1)

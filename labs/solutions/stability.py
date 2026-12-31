"""8.5 固定同一批逐词损失，仅改变归约和权重。"""
import torch


def reduce_tokens(token_loss, valid, mode, cap):
    """[N,T] 损失与布尔掩码。mode 选 sequence、token 或 constant，cap 为统一答案长度上限。"""
    lengths = valid.sum(1)
    if (lengths == 0).any() or (lengths > cap).any():
        raise ValueError("检查有效回答长度和上限")
    rows = token_loss.masked_fill(~valid, 0.).sum(1)
    if mode == 'sequence':
        return (rows / lengths).mean()
    if mode == 'token':
        return rows.sum() / lengths.sum()
    if mode == 'constant':
        return rows.sum() / (len(rows)*cap)
    raise ValueError("未知的归约方式")


def policy_entropy(logits, valid):
    """logits[N,T,V] 取有限值，valid[N,T]。先沿词表计算每个前缀的熵，再平均有效位置。"""
    if not valid.any():
        raise ValueError("没有有效词")
    logp = logits[valid].log_softmax(-1)
    return -(logp.exp() * logp).sum(-1).mean()

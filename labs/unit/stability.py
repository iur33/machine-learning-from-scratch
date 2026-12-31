"""8.5 固定同一批逐词损失，仅改变归约和权重。"""
import torch


def reduce_tokens(token_loss, valid, mode, cap):
    """[N,T] 损失与布尔掩码。mode 选 sequence、token 或 constant，cap 为统一答案长度上限。"""
    raise NotImplementedError("请补全 reduce_tokens")


def policy_entropy(logits, valid):
    """logits[N,T,V] 取有限值，valid[N,T]。先沿词表计算每个前缀的熵，再平均有效位置。"""
    raise NotImplementedError("请补全 policy_entropy")

"""4.2 把已投影的 Q、K、V 拆成同样多的头，再拼回原顺序。"""
import math


def split_heads(x, heads):
    """[B,T,D] → [B,H,T,d]。不能整除时显式拒绝。"""
    raise NotImplementedError("请补全 split_heads")


def join_heads(x):
    """[B,H,T,d] → [B,T,H*d]。"""
    raise NotImplementedError("请补全 join_heads")


def multihead(q, k, v, heads, wo):
    """三个输入均为 [B,T,D]，wo 为数学右乘矩阵 [D,D]，返回 [B,T,D]。"""
    raise NotImplementedError("请补全 multihead")

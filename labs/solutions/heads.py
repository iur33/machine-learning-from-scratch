"""4.2 把已投影的 Q、K、V 拆成同样多的头，再拼回原顺序。"""
import math


def split_heads(x, heads):
    """[B,T,D] → [B,H,T,d]。不能整除时显式拒绝。"""
    b, t, width = x.shape
    if heads < 1 or width % heads:
        raise ValueError("总宽度应能被正整数头数整除")
    return x.reshape(b, t, heads, width // heads).transpose(1, 2)


def join_heads(x):
    """[B,H,T,d] → [B,T,H*d]。"""
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape(b, t, h * d)


def multihead(q, k, v, heads, wo):
    """三个输入均为 [B,T,D]，wo 为数学右乘矩阵 [D,D]，返回 [B,T,D]。"""
    qh, kh, vh = (split_heads(a, heads) for a in (q, k, v))
    score = qh @ kh.transpose(-2, -1) / math.sqrt(qh.size(-1))
    out = score.softmax(-1) @ vh
    return join_heads(out) @ wo

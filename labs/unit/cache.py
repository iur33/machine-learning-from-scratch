"""5.4 单次增量计算。Q 的头数允许是 KV 头数的整数倍。"""
import torch
from .mask import allowed, masked_attention
from .rope import rotary


def cached_gqa(q, k, v, past=None):
    """三个输入只含新词。返回 [B,Hq,Tnew,dv] 以及未复制头的 (K,V) 缓存。"""
    raise NotImplementedError("请补全 cached_gqa")

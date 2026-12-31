"""联调 2 · 按非均匀分块做带旋转位置编码的分组查询，再拼头和投影。"""
import torch
from labs.unit.cache import cached_gqa
from labs.unit.heads import join_heads


def stream(q,k,v,lengths,wo):
    """无填充，q[B,Hq,T,d]、k[B,Hk,T,d]、v[B,Hk,T,dv]，输入都未旋转。
    lengths 为正整数分块大小列表，覆盖整段 T。wo[Hq*dv,D]。
    返回投影结果 [B,T,D]、最终紧凑 (K,V) 与逐块累计缓存长度列表。
    """
    raise NotImplementedError("请补全 stream")

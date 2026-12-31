"""联调 2 · 按非均匀分块做带旋转位置编码的分组查询，再拼头和投影。"""
import torch
from .cache import cached_gqa
from .heads import join_heads


def stream(q,k,v,lengths,wo):
    """无填充，q[B,Hq,T,d]、k[B,Hk,T,d]、v[B,Hk,T,dv]，输入都未旋转。
    lengths 为正整数分块大小列表，覆盖整段 T。wo[Hq*dv,D]。
    返回投影结果 [B,T,D]、最终紧凑 (K,V) 与逐块累计缓存长度列表。
    """
    if not lengths or not all(type(n) is int and n>0 for n in lengths):
        raise ValueError("分块大小必须是正整数")
    if any(t.shape[-2]!=sum(lengths) for t in (q,k,v)):
        raise ValueError("分块应刚好覆盖完整序列")
    cache=None
    trace=[]
    outputs=[]
    start=0
    for n in lengths:
        end=start+n
        new=[a[:,:,start:end] for a in (q,k,v)]
        heads,cache=cached_gqa(*new,past=cache)
        outputs.append(join_heads(heads)@wo)
        trace.append(cache[0].size(-2))
        start=end
    return torch.cat(outputs,dim=1),cache,trace

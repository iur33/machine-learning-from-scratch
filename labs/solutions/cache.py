"""5.4 单次增量计算。Q 的头数允许是 KV 头数的整数倍。"""
import torch
from .mask import allowed, masked_attention
from .rope import rotary


def cached_gqa(q, k, v, past=None):
    """三个输入只含新词。返回 [B,Hq,Tnew,dv] 以及未复制头的 (K,V) 缓存。"""
    hq, hk = q.size(1), k.size(1)
    if not hk or hq % hk or v.size(1) != hk:
        raise ValueError("每个 KV 头必须服务同样多的查询头")
    n = 0 if past is None else past[0].size(-2)
    q, k = rotary(q, n), rotary(k, n)
    if past is not None:
        k = torch.cat((past[0], k), -2)
        v = torch.cat((past[1], v), -2)
    valid = torch.ones(k.size(0), k.size(-2), dtype=torch.bool, device=k.device)
    mask = allowed(valid, q.size(-2))
    keys = k.repeat_interleave(hq // hk, dim=1)
    values = v.repeat_interleave(hq // hk, dim=1)
    out, _ = masked_attention(q, keys, values, mask)
    return out, (k, v)

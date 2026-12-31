"""4.3 统一约定 True 表示允许。失效查询的输出明确置零。"""
import math
import torch


def allowed(valid, nq):
    """valid 为 [B,Tk] 布尔张量，查询是键序列末尾 nq 项。输出 [B,1,nq,Tk]。"""
    nk = valid.size(1)
    if not (1 <= nq <= nk and valid.dtype == torch.bool):
        raise ValueError("请检查查询长度和有效位类型")
    pos = torch.arange(nk, device=valid.device)
    causal = pos[-nq:, None] >= pos[None, :]
    return (causal & valid[:, None, None, :]
            & valid[:, None, -nq:, None])


def masked_attention(q, k, v, keep):
    """输入为已拆头张量，keep 可广播到分数。返回加权输出与逐项权重。"""
    score = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    score = score.masked_fill(~keep, -torch.inf)
    safe = torch.where(keep.any(-1, keepdim=True), score, 0.0)
    weights = safe.softmax(-1).masked_fill(~keep, 0.0)
    return weights @ v, weights

"""联调 4 · 对同一提示的两条回答计算序列分数，再比较相对于参考策略的变化。"""
import torch
from .sft import sequence_logp
from .dpo import dpo_loss


def pair_scores(logits,ids,target,valid):
    """logits[B,2,T,V]，其余 [B,2,T]，先优选后拒选。只计回答，左右填充均可能。
    target 为未移位标记。仅当前词和前一位置都真实且当前词为回答时才计入。返回总分 [B,2]。
    """
    if logits.ndim!=4 or logits.size(1)!=2:
        raise ValueError("每个问题需要一对回答")
    keep=target&valid
    keep[...,0]=False
    keep[...,1:] &= valid[...,:-1]
    if not keep.any(-1).all():
        raise ValueError("每条回答至少一个有效目标")
    b,_,t,v=logits.shape
    score=sequence_logp(logits.reshape(-1,t,v),ids.reshape(-1,t),keep.reshape(-1,t))
    return score.reshape(b,2)


def preference(policy,reference,ids,target,valid,beta):
    """两套未归一化 logits。冻结参考策略，返回 DPO 平均损失和带 beta 的逐题间隔。"""
    p=pair_scores(policy,ids,target,valid)
    with torch.no_grad():
        base=pair_scores(reference,ids,target,valid)
    return dpo_loss(p,base,beta)

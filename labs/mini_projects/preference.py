"""联调 4 · 对同一提示的两条回答计算序列分数，再比较相对于参考策略的变化。"""
import torch
from labs.unit.sft import sequence_logp
from labs.unit.dpo import dpo_loss


def pair_scores(logits,ids,target,valid):
    """logits[B,2,T,V]，其余 [B,2,T]，先优选后拒选。只计回答，左右填充均可能。
    target 为未移位标记。仅当前词和前一位置都真实且当前词为回答时才计入。返回总分 [B,2]。
    """
    raise NotImplementedError("请补全 pair_scores")


def preference(policy,reference,ids,target,valid,beta):
    """两套未归一化 logits。冻结参考策略，返回 DPO 平均损失和带 beta 的逐题间隔。"""
    raise NotImplementedError("请补全 preference")

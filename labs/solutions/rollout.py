"""联调 5 · 从指定动作的对数概率到分组策略更新。"""
from .grpo import group_advantage,grpo_loss


def actions(logits,ids):
    """分数 [B,G,T,V]，编号 [B,G,T]，一次移位后提取采到的词，返回 [B,G,T-1] 对数概率。"""
    logp=logits[...,:-1,:].log_softmax(-1)
    return logp.gather(-1,ids[...,1:,None]).squeeze(-1)


def rollout(policy,old,reference,ids,target,valid,rewards,clip,beta):
    """三套 logits 与 actions 参数同形。target 和 valid 为未移位布尔掩码 [B,G,T]。
    奖励 [B,G]。按组总体标准差归一化，epsilon=1e-6。先按每条回答平均，再等权平均。
    返回损失、有效词平均 KL 估计、有效裁剪率与组优势。仅当前策略可求导。
    """
    if rewards.ndim!=2 or rewards.shape!=ids.shape[:2] or rewards.size(1)<2:
        raise ValueError("每个提示至少两条回答，且不要打散组")
    mask=target[...,1:] & valid[...,1:] & valid[...,:-1]
    adv=group_advantage(rewards)
    p=actions(policy,ids)
    pold=actions(old.detach(),ids)
    pref=actions(reference.detach(),ids)
    loss,kl,active=grpo_loss(p,pold,pref,mask,adv,clip=clip,beta=beta)
    return loss,kl,active,adv

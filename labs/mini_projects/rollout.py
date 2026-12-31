"""联调 5 · 从指定动作的对数概率到分组策略更新。"""
from labs.unit.grpo import group_advantage,grpo_loss


def actions(logits,ids):
    """分数 [B,G,T,V]，编号 [B,G,T]，一次移位后提取采到的词，返回 [B,G,T-1] 对数概率。"""
    raise NotImplementedError("请补全 actions")


def rollout(policy,old,reference,ids,target,valid,rewards,clip,beta):
    """三套 logits 与 actions 参数同形。target 和 valid 为未移位布尔掩码 [B,G,T]。
    奖励 [B,G]。按组总体标准差归一化，epsilon=1e-6。先按每条回答平均，再等权平均。
    返回损失、有效词平均 KL 估计、有效裁剪率与组优势。仅当前策略可求导。
    """
    raise NotImplementedError("请补全 rollout")

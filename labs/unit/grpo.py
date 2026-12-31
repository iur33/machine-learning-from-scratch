"""8.4 提示分组、逐词策略比、回答平均。可切换为整批有效词归约。"""
import torch


def group_advantage(rewards, eps=1e-6):
    """[B,G]，按组总体标准差归一化；全同组返回 0。"""
    raise NotImplementedError("请补全 group_advantage")


def grpo_loss(logp, old, ref, mask, adv, clip=0.2, beta=0.02, token_mean=False):
    """对数概率及掩码为 [B,G,T]，优势为 [B,G]。返回负目标、KL 样本均值和有效裁剪率。"""
    raise NotImplementedError("请补全 grpo_loss")

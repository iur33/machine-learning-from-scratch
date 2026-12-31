"""8.4 提示分组、逐词策略比、回答平均。可切换为整批有效词归约。"""
import torch


def group_advantage(rewards, eps=1e-6):
    """[B,G]，按组总体标准差归一化；全同组返回 0。"""
    a = rewards.detach()
    diff = a - a.mean(1, keepdim=True)
    std = diff.square().mean(1, keepdim=True).sqrt()
    return diff / (std + eps)


def grpo_loss(logp, old, ref, mask, adv, clip=0.2, beta=0.02, token_mean=False):
    """对数概率及掩码为 [B,G,T]，优势为 [B,G]。返回负目标、KL 样本均值和有效裁剪率。"""
    if not mask.any(-1).all():
        raise ValueError("每条回答至少要有一个有效动作")
    gap = (logp - old.detach()).masked_fill(~mask, 0.)
    ratio = gap.exp()
    raw = ratio * adv.detach()[..., None]
    bounded = ratio.clamp(1-clip, 1+clip) * adv.detach()[..., None]
    delta = (ref.detach() - logp).masked_fill(~mask, 0.)
    kl = torch.expm1(delta) - delta
    loss = (beta*kl - torch.minimum(raw, bounded)).masked_fill(~mask, 0.)
    if token_mean:
        out = loss.sum() / mask.sum()
    else:
        out = (loss.sum(-1) / mask.sum(-1)).mean()
    active = ((raw > bounded) & mask).sum() / mask.sum()
    return out, kl.detach().sum() / mask.sum(), active.detach()

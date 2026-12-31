"""8.1 PPO 的策略项。传入已经抽取出的实际动作对数概率。"""
import torch


def clipped_loss(logp, old, adv, valid, eps=.2):
    """四个 [B,T]，最后一个为布尔掩码。返回负目标、越界率、真正截平率。"""
    if not valid.any() or not 0 <= eps < 1:
        raise ValueError("检查有效动作或裁剪宽度")
    ratio = (logp[valid] - old.detach()[valid]).exp()
    a = adv.detach()[valid]
    bounded = ratio.clamp(1-eps, 1+eps)
    raw, limited = ratio * a, bounded * a
    loss = -torch.minimum(raw, limited).mean()
    outside = (ratio != bounded).double().mean()
    active = (raw > limited).double().mean()
    return loss, outside, active


def sampled_kl(logp, ref, valid):
    """同形 [B,T]，抽样自当前策略时估计 KL(current || ref)，仅返回监控量。"""
    if not valid.any():
        raise ValueError("没有可用样本")
    delta = (ref.detach()[valid] - logp.detach()[valid]).double()
    return (torch.expm1(delta) - delta).mean()

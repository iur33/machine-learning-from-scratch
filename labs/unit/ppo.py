"""8.1 PPO 的策略项。传入已经抽取出的实际动作对数概率。"""
import torch


def clipped_loss(logp, old, adv, valid, eps=.2):
    """四个 [B,T]，最后一个为布尔掩码。返回负目标、越界率、真正截平率。"""
    raise NotImplementedError("请补全 clipped_loss")


def sampled_kl(logp, ref, valid):
    """同形 [B,T]，抽样自当前策略时估计 KL(current || ref)，仅返回监控量。"""
    raise NotImplementedError("请补全 sampled_kl")

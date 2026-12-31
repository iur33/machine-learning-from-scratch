"""7.3 离散动作。TD 目标作为常数，真实终止的后继价值为零。"""
import torch
from torch.nn import functional as F


def target(r, done, next_q, gamma, action=None):
    """r、done 为 [B]，next_q 为 [B,A]。若给出实际后继动作 [B] 用 SARSA，否则取最大值。"""
    if action is None:
        v = next_q.max(-1).values
    else:
        v = next_q.gather(1, action[:, None]).squeeze(1)
    return (r + gamma * v.masked_fill(done, 0.)).detach()


def dqn_loss(q, act, y):
    """q[B,A]，实际动作和目标 [B]。只拟合已选动作，返回 Smooth L1 均值。"""
    chosen = q.gather(1, act[:, None]).squeeze(1)
    return F.smooth_l1_loss(chosen, y.detach(), beta=1.)

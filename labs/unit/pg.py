"""7.4 单条或多条同长度轨迹，批平均、时间求和。"""
import torch


def reinforce(logits, actions, returns, baseline, gamma):
    """logits[B,T,A]，其他张量均为 [B,T]。返回有外层折扣的最小化目标，优势停止梯度。"""
    raise NotImplementedError("请补全 reinforce")


def exact_bandit(logits, rewards):
    """单状态单次决策，枚举所有动作。输入两个 [A] 向量，返回期望奖励及其对分数的解析梯度。"""
    raise NotImplementedError("请补全 exact_bandit")

"""7.2 末状态不入表。转移概率行和不足 1 的部分流入终点，续值为零。"""
import torch


def backup(p, reward, policy, value, gamma):
    """p[S,A,S]，期望即时奖励与策略 [S,A]，旧值 [S]。返回 Q 表、策略与贪心备份。"""
    raise NotImplementedError("请补全 backup")


def evaluate(p, reward, policy, gamma):
    """解固定策略的线性方程，要求系统可逆，返回 [S]。"""
    raise NotImplementedError("请补全 evaluate")


def iterate(p, reward, gamma, steps):
    """初值为 0，同步做 steps 次最优备份，返回最后的 V 表。"""
    raise NotImplementedError("请补全 iterate")

"""8.6 以问题为重采样单位。一行一个问题，不把同题的多条输出拆开。"""
import math
import torch


def pass_at_k(n, c, k):
    """每题 n 条中 c 条正确。返回不放回抽 k 条至少命中一次的概率。"""
    raise NotImplementedError("请补全 pass_at_k")


def paired_interval(before, after, draws=2000, seed=0):
    """同一批问题的两个一维 CPU 评分。返回平均差和配对重采样的 2.5%、97.5% 分位数。"""
    raise NotImplementedError("请补全 paired_interval")

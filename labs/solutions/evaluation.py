"""8.6 以问题为重采样单位。一行一个问题，不把同题的多条输出拆开。"""
import math
import torch


def pass_at_k(n, c, k):
    """每题 n 条中 c 条正确。返回不放回抽 k 条至少命中一次的概率。"""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("检查 n、c 和 k")
    if n - c < k:
        return 1.
    return -math.expm1(sum(math.log1p(-c/(n-i)) for i in range(k)))


def paired_interval(before, after, draws=2000, seed=0):
    """同一批问题的两个一维 CPU 评分。返回平均差和配对重采样的 2.5%、97.5% 分位数。"""
    if before.shape != after.shape or before.ndim != 1 or not before.numel():
        raise ValueError("两个分数列表应逐题对齐")
    diff = after.double() - before.double()
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randint(len(diff), (draws,len(diff)), generator=rng)
    means = diff[ids].mean(1)
    return torch.stack([diff.mean(),means.quantile(.025),means.quantile(.975)])

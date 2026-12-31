"""1.3 学习手写稳定计算，不调用 torch.softmax 或交叉熵封装。"""
import torch


def log_prob(z, temperature=1.):
    """z[N,C] 为有限分数，温度为正。返回逐行 log Softmax。"""
    if temperature <= 0:
        raise ValueError("温度应大于 0")
    shifted = (z-z.max(-1,keepdim=True).values)/temperature
    return shifted-shifted.exp().sum(-1,keepdim=True).log()


def ce(z, y, temperature=1.):
    """真实标签 y[N,C] 是逐行归一的分布。返回批平均交叉熵和对原分数的解析梯度。"""
    if y.shape!=z.shape or (y<0).any() or not torch.allclose(y.sum(1),torch.ones_like(y[:,0])):
        raise ValueError("要求逐行归一的目标分布")
    lp=log_prob(z,temperature)
    loss=-(y*lp).sum(1).mean()
    return loss,(lp.exp()-y)/(len(y)*temperature)


def jacobian(p):
    """单个归一概率向量 [C]，返回温度 1 时概率对分数的雅可比矩阵 [C,C]。"""
    return torch.diag(p)-p[:,None]*p[None,:]

"""1.2 固定观测，比较不同参数下的对数似然。"""
import math
import torch


def bernoulli(y, a=2., b=2.):
    """一维非空 0/1 向量。给定 a,b>1，返回成功率的 MLE、MAP 与后验均值。"""
    if a<=1 or b<=1 or not y.numel() or not ((y==0)|(y==1)).all():
        raise ValueError("需二元观测与内部后验众数")
    k, n = y.double().sum(), y.numel()
    return k/n,(k+a-1)/(n+a+b-2),(k+a)/(n+a+b)


def gaussian_nll(y, means, sigma):
    """观测 y[N]，候选均值 means[M,N]，固定正标准差。每个候选返回总负对数似然 [M]。"""
    if sigma<=0 or y.ndim!=1 or means.ndim!=2 or means.shape[1]!=len(y):
        raise ValueError("检查标准差与候选维度")
    error = (y[None,:] - means)/sigma
    return .5*error.square().sum(-1) + len(y)*math.log(sigma*math.sqrt(2*math.pi))


def binary_nll(z, y):
    """同形分数与二元标签。稳定计算平均伯努利负对数似然。"""
    return (torch.nn.functional.softplus(z) - y*z).mean()

"""1.1 数学右乘权重 [D,K]。x 可以有一个以上的样本轴。"""
import torch


def affine(x, w, bias):
    """x[...,D]，w[D,K]，bias[K]。严格校验偏置形状，返回 [...,K]。"""
    if x.ndim<2 or w.ndim!=2 or x.shape[-1]!=w.shape[0] or bias.shape!=(w.shape[1],):
        raise ValueError("检查输入特征、权重方向和偏置长度")
    return x @ w + bias


def backward(x, w, g):
    """x[...,D]，w[D,K]，上游 g[...,K]。手写输入、权重、偏置三个梯度。"""
    flat_x = x.reshape(-1, x.shape[-1])
    flat_g = g.reshape(-1, w.shape[-1])
    return g @ w.T, flat_x.T @ flat_g, flat_g.sum(0)


def standardize(x):
    """[N,D] 每列减均值再除以总体标准差。常数列返回 0。"""
    center = x - x.mean(0, keepdim=True)
    sd = center.square().mean(0, keepdim=True).sqrt()
    return center / torch.where(sd>0,sd,torch.ones_like(sd))

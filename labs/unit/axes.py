"""1.1 数学右乘权重 [D,K]。x 可以有一个以上的样本轴。"""
import torch


def affine(x, w, bias):
    """x[...,D]，w[D,K]，bias[K]。严格校验偏置形状，返回 [...,K]。"""
    raise NotImplementedError("请补全 affine")


def backward(x, w, g):
    """x[...,D]，w[D,K]，上游 g[...,K]。手写输入、权重、偏置三个梯度。"""
    raise NotImplementedError("请补全 backward")


def standardize(x):
    """[N,D] 每列减均值再除以总体标准差。常数列返回 0。"""
    raise NotImplementedError("请补全 standardize")

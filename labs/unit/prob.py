"""1.2 固定观测，比较不同参数下的对数似然。"""
import math
import torch


def bernoulli(y, a=2., b=2.):
    """一维非空 0/1 向量。给定 a,b>1，返回成功率的 MLE、MAP 与后验均值。"""
    raise NotImplementedError("请补全 bernoulli")


def gaussian_nll(y, means, sigma):
    """观测 y[N]，候选均值 means[M,N]，固定正标准差。每个候选返回总负对数似然 [M]。"""
    raise NotImplementedError("请补全 gaussian_nll")


def binary_nll(z, y):
    """同形分数与二元标签。稳定计算平均伯努利负对数似然。"""
    raise NotImplementedError("请补全 binary_nll")

"""1.3 学习手写稳定计算，不调用 torch.softmax 或交叉熵封装。"""
import torch


def log_prob(z, temperature=1.):
    """z[N,C] 为有限分数，温度为正。返回逐行 log Softmax。"""
    raise NotImplementedError("请补全 log_prob")


def ce(z, y, temperature=1.):
    """真实标签 y[N,C] 是逐行归一的分布。返回批平均交叉熵和对原分数的解析梯度。"""
    raise NotImplementedError("请补全 ce")


def jacobian(p):
    """单个归一概率向量 [C]，返回温度 1 时概率对分数的雅可比矩阵 [C,C]。"""
    raise NotImplementedError("请补全 jacobian")

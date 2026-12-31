"""2.2 任意隐藏层数。数学右乘方向。完全手写交叉熵反传。"""
import torch


def manual(x, weights, biases, target):
    """x[N,D]，逐层权重 [入,出]、偏置 [出]，整数标签 [N]。
    隐层用 ReLU，末层输出原始分数。返回平均交叉熵、dX、按正序排列的 dW 和 db 列表。
    不得调用 backward / autograd.grad。零点处 ReLU 导数取 0。
    """
    raise NotImplementedError("请补全 manual")


def two_modes(x):
    """标量计算图 u=x²，v=exp(u)，f=sqrt(u+v)+cos(u+v)。返回前向传播导数与反向传播导数。"""
    raise NotImplementedError("请补全 two_modes")

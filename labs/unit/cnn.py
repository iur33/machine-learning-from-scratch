"""3.1 单通道的互相关、池化以及跳连。"""
import torch


def corr2d(x,k,stride=1,pad=0):
    """二维输入与二维核。四周填 pad 圈零，等步幅互相关。不要调用 conv2d。"""
    raise NotImplementedError("请补全 corr2d")


def maxpool2_grad(x,g,stride):
    """有效 2×2 最大池化对输入的梯度。g 是上游梯度。平局取行优先首项，重叠处累加。"""
    raise NotImplementedError("请补全 maxpool2_grad")


def residual_grad(x,w,g):
    """行样本 x[N,D]。y=x+ReLU(x@w)，w[D,D]，g=dL/dy。返回 dL/dx。"""
    raise NotImplementedError("请补全 residual_grad")

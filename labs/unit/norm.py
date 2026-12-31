"""2.5 统一使用 [B,T,D]。各特征的缩放和偏置均为 [D]。"""
import math
import torch


def batch_train(x, gain, bias, running_mean, running_var, momentum, eps):
    """BN 训练步，无填充。前向用总体方差，更新历史用样本方差。返回输出和新的两份历史值。"""
    raise NotImplementedError("请补全 batch_train")


def layer(x, gain, bias, eps):
    """逐位置 LayerNorm。只沿最后一轴求总体方差。"""
    raise NotImplementedError("请补全 layer")


def rms(x, gain, eps):
    """逐位置 RMSNorm，无偏置。"""
    raise NotImplementedError("请补全 rms")


def stds(d_in,d_out):
    """给定正的输入与输出宽度。返回 Xavier 正态与 ReLU 下 He 正态的推荐标准差。"""
    raise NotImplementedError("请补全 stds")

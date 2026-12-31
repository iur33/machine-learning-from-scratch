"""2.5 统一使用 [B,T,D]。各特征的缩放和偏置均为 [D]。"""
import math
import torch


def batch_train(x, gain, bias, running_mean, running_var, momentum, eps):
    """BN 训练步，无填充。前向用总体方差，更新历史用样本方差。返回输出和新的两份历史值。"""
    n = x.shape[0]*x.shape[1]
    if n < 2:
        raise ValueError("每个通道至少两个观测")
    mean = x.mean((0,1))
    var = (x-mean).square().mean((0,1))
    y = gain*(x-mean)/torch.sqrt(var+eps)+bias
    new_m = (1-momentum)*running_mean + momentum*mean.detach()
    new_v = (1-momentum)*running_var + momentum*var.detach()*n/(n-1)
    return y,new_m,new_v


def layer(x, gain, bias, eps):
    """逐位置 LayerNorm。只沿最后一轴求总体方差。"""
    a = x - x.mean(-1,keepdim=True)
    return gain*a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)+bias


def rms(x, gain, eps):
    """逐位置 RMSNorm，无偏置。"""
    return gain*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)


def stds(d_in,d_out):
    """给定正的输入与输出宽度。返回 Xavier 正态与 ReLU 下 He 正态的推荐标准差。"""
    return math.sqrt(2/(d_in+d_out)), math.sqrt(2/d_in)

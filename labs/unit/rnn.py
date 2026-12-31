"""3.2 单层 tanh RNN，时间轴在第 2 维，时间从左至右。"""
import torch


def forward(x,h0,u,w,b):
    """x[B,T,D]，h0[B,H]，u[D,H]，w[H,H]，b[H]。返回所有更新后的状态 [B,T,H]。"""
    raise NotImplementedError("请补全 forward")


def bptt(x,h0,u,w,b,grad):
    """grad[B,T,H] 是损失直接作用在各步输出的梯度。手推 dX、dh0、dU、dW、db 并依次返回。"""
    raise NotImplementedError("请补全 bptt")

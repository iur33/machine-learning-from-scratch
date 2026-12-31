"""7.5 两种边界。next_v 是重置前的后继观测对应的价值。"""
import torch


@torch.no_grad()
def advantages(r, v, next_v, terminated, truncated, gamma, lam):
    """输入除最后两个系数外均为 [B,T]。返回未标准化优势与价值回归目标。"""
    raise NotImplementedError("请补全 advantages")

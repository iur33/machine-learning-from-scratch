"""3.3 对齐 PyTorch 的门顺序与权重存储方向 [门数×H,输入宽度]。"""
import torch


def lstm(x,h,c,wi,wh,bi,bh):
    """x[B,D]，h 和 c 均为 [B,H]。四组门按 i、f、g、o 排列。返回新 h 与新 c。"""
    raise NotImplementedError("请补全 lstm")


def gru(x,h,wi,wh,bi,bh):
    """按 PyTorch GRUCell 的 r、z、n 顺序。重置门乘在隐藏态线性投影之后。返回新 h。"""
    raise NotImplementedError("请补全 gru")


def memory(f):
    """给定遗忘门数值 [B,T,H]，其他通路固定，只返回直接路径系数 [B,H]。"""
    raise NotImplementedError("请补全 memory")

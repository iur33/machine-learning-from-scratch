"""4.4 相邻坐标配对的旋转位置编码。"""
import torch


def rotary(x, offset=0, base=10000.0):
    """x 为 [B,H,T,d]，offset 是起始位置。返回同形、同精度张量。"""
    raise NotImplementedError("请补全 rotary")

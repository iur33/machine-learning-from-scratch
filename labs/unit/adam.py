"""2.3 纯函数版本，输入均为更新前的状态。"""
import torch


def momentum(w, g, v, lr, beta):
    """EMA 型动量 v=beta*v+(1-beta)*g。返回 (新参数, 未修正动量)。"""
    raise NotImplementedError("请补全 momentum")


def adamw(w, g, m, v, t, lr, betas=(.9,.999), eps=1e-8, decay=.01):
    """按元素更新。步数 t 从 1 开始，epsilon 在根号外。返回新参数、未修正的 m、v。"""
    raise NotImplementedError("请补全 adamw")

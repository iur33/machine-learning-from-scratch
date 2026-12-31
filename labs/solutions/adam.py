"""2.3 纯函数版本，输入均为更新前的状态。"""
import torch


def momentum(w, g, v, lr, beta):
    """EMA 型动量 v=beta*v+(1-beta)*g。返回 (新参数, 未修正动量)。"""
    v = beta*v + (1-beta)*g
    return w-lr*v,v


def adamw(w, g, m, v, t, lr, betas=(.9,.999), eps=1e-8, decay=.01):
    """按元素更新。步数 t 从 1 开始，epsilon 在根号外。返回新参数、未修正的 m、v。"""
    if t<1:
        raise ValueError("t 从 1 开始")
    b1,b2 = betas
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g.square()
    mhat = m/(1-b1**t)
    vhat = v/(1-b2**t)
    step = mhat/(vhat.sqrt()+eps)
    return (1-lr*decay)*w-lr*step,m,v

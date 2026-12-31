"""2.2 任意隐藏层数。数学右乘方向。完全手写交叉熵反传。"""
import torch


def manual(x, weights, biases, target):
    """x[N,D]，逐层权重 [入,出]、偏置 [出]，整数标签 [N]。
    隐层用 ReLU，末层输出原始分数。返回平均交叉熵、dX、按正序排列的 dW 和 db 列表。
    不得调用 backward / autograd.grad。零点处 ReLU 导数取 0。
    """
    if not weights or len(weights)!=len(biases):
        raise ValueError("每层都应有一份权重和一份偏置")
    states = [x]
    pre = []
    for i, (w, b) in enumerate(zip(weights,biases)):
        z = states[-1] @ w + b
        pre.append(z)
        if i+1 < len(weights):
            states.append(z.relu())
    logp = pre[-1].log_softmax(-1)
    rows = torch.arange(len(x), device=x.device)
    loss = -logp[rows,target].mean()
    delta = logp.exp()
    delta[rows,target] -= 1
    delta = delta / len(x)
    dw, db = [], []
    for i in reversed(range(len(weights))):
        dw.append(states[i].T @ delta)
        db.append(delta.sum(0))
        upstream = delta @ weights[i].T
        if i > 0:
            delta = upstream * (pre[i-1] > 0)
    return loss, upstream, dw[::-1], db[::-1]


def two_modes(x):
    """标量计算图 u=x²，v=exp(u)，f=sqrt(u+v)+cos(u+v)。返回前向传播导数与反向传播导数。"""
    u = x*x
    v = u.exp()
    s = u+v
    udot = 2*x
    vdot = v*udot
    sdot = udot+vdot
    fdot = sdot/(2*s.sqrt()) - s.sin()*sdot
    bar_s = 1/(2*s.sqrt()) - s.sin()
    bar_v = bar_s
    bar_u = bar_s + bar_v*v
    return fdot, bar_u*2*x

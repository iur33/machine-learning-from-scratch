"""3.2 单层 tanh RNN，时间轴在第 2 维，时间从左至右。"""
import torch


def forward(x,h0,u,w,b):
    """x[B,T,D]，h0[B,H]，u[D,H]，w[H,H]，b[H]。返回所有更新后的状态 [B,T,H]。"""
    h=h0
    rows=[]
    for xt in x.unbind(1):
        h=torch.tanh(xt@u+h@w+b)
        rows.append(h)
    return torch.stack(rows,dim=1)


def bptt(x,h0,u,w,b,grad):
    """grad[B,T,H] 是损失直接作用在各步输出的梯度。手推 dX、dh0、dU、dW、db 并依次返回。"""
    states=forward(x,h0,u,w,b)
    dx,du,dw,db=[torch.zeros_like(a) for a in (x,u,w,b)]
    future=torch.zeros_like(h0)
    for t in reversed(range(x.size(1))):
        prev=h0 if t==0 else states[:,t-1]
        da=(grad[:,t]+future)*(1-states[:,t].square())
        du+=x[:,t].T@da
        dw+=prev.T@da
        db+=da.sum(0)
        dx[:,t]=da@u.T
        future=da@w.T
    return dx,future,du,dw,db

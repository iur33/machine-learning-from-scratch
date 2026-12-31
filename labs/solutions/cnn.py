"""3.1 单通道的互相关、池化以及跳连。"""
import torch


def corr2d(x,k,stride=1,pad=0):
    """二维输入与二维核。四周填 pad 圈零，等步幅互相关。不要调用 conv2d。"""
    if stride<1 or pad<0:
        raise ValueError("步幅应为正，填充不能为负")
    h,w=k.shape
    board=x.new_zeros(x.size(0)+2*pad,x.size(1)+2*pad)
    board[pad:pad+x.size(0),pad:pad+x.size(1)]=x
    if h>board.size(0) or w>board.size(1):
        raise ValueError("窗口大于填充后图像")
    rows=[]
    for i in range(0,board.size(0)-h+1,stride):
        cells=[]
        for j in range(0,board.size(1)-w+1,stride):
            cells.append((board[i:i+h,j:j+w]*k).sum())
        rows.append(torch.stack(cells))
    return torch.stack(rows)


def maxpool2_grad(x,g,stride):
    """有效 2×2 最大池化对输入的梯度。g 是上游梯度。平局取行优先首项，重叠处累加。"""
    out=torch.zeros_like(x)
    for i in range(len(g)):
        for j in range(g.size(1)):
            y,z = i*stride,j*stride
            pos=int(x[y:y+2,z:z+2].reshape(-1).argmax())
            out[y+pos//2,z+pos%2]+=g[i,j]
    return out


def residual_grad(x,w,g):
    """行样本 x[N,D]。y=x+ReLU(x@w)，w[D,D]，g=dL/dy。返回 dL/dx。"""
    return g+(g*((x@w)>0))@w.T

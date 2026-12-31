"""5.6 教学用稀疏路由。每个专家都是从 D 到 D 的函数。"""
import torch


def route(x, logits, experts, k):
    """x: [N,D]，logits: [N,E]。返回输出、各专家接收次数、归一化门值。"""
    if logits.size(1) != len(experts) or not 1 <= k <= len(experts):
        raise ValueError("专家数量或 k 不合法")
    ids = torch.argsort(logits,dim=1,descending=True,stable=True)[:,:k]
    weight = logits.gather(1,ids).softmax(-1)
    out = torch.zeros_like(x)
    for i,expert in enumerate(experts):
        row,slot = (ids == i).nonzero(as_tuple=True)
        if row.numel():
            y = expert(x[row]) * weight[row,slot,None]
            out = out.index_add(0,row,y)
    count = torch.bincount(ids.flatten(),minlength=len(experts))
    return out,count,weight

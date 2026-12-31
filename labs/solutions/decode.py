"""5.3 教学约定：先温度，再 top-k，重新归一后再 top-p。"""
import torch


def filtered(logits, temperature=1., k=None, p=1.):
    """输入 [B,V] 有限分数。相同分数保留较小编号，返回原词表顺序的概率。"""
    if not (temperature>0 and 0<p<=1):
        raise ValueError("要求正温度及 0<p<=1")
    v = logits.size(-1)
    if k is None:
        k = v
    if type(k) is not int or not 1 <= k <= v:
        raise ValueError("k 超出词表")
    score, ids = torch.sort(logits,dim=-1,descending=True,stable=True)
    top = (score[...,:k] / temperature).softmax(-1)
    before = torch.cat([torch.zeros_like(top[...,:1]),top.cumsum(-1)[...,:-1]],-1)
    if p < 1:
        top = top.masked_fill(before >= p,0.)
    top = top / top.sum(-1,keepdim=True)
    return torch.zeros_like(logits).scatter(-1,ids[...,:k],top)


def beam_step(prefix_logp, next_logp, width):
    """固定长度且没有结束符的单步束扩展。返回父束编号、词编号、累计分数。"""
    score = prefix_logp[:, None] + next_logp
    values, indices = score.flatten().topk(width)
    return indices // score.size(1), indices % score.size(1), values

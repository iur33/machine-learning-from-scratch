"""9.3 逐题比较，保留题目身份和分母。"""
import torch


def flips(before, after):
    """[S,N] 布尔标记。返回 [S,4]，每行依次为改对、改错、都对、都错的题数。"""
    if before.shape != after.shape or before.ndim!=2:
        raise ValueError("要求两组同形的种子和题目")
    masks = (~before & after, before & ~after, before & after, ~before & ~after)
    return torch.stack([x.sum(1) for x in masks],dim=1)


def collapse(policy, ref, beta):
    """[N,2] 优选、拒选整句 log P。返回带系数间隔及双降且间隔上升的逐题标记。"""
    change = policy - ref
    margin = beta * (change[:,0] - change[:,1])
    return margin, (change<0).all(1) & (margin>0)

"""冻结一个注意力头，在副本的 Q、V 上安装 LoRA。"""
from copy import deepcopy

import torch


def adapt(attention, adapter_type, rank, alpha):
    new = deepcopy(attention).requires_grad_(False)
    new.q = adapter_type(new.q, rank, alpha)
    new.v = adapter_type(new.v, rank, alpha)
    return new


@torch.no_grad()
def merged_copy(adapted):
    new = deepcopy(adapted)
    for name in ("q", "v"):
        branch = getattr(new, name)
        layer = branch.base
        layer.weight.copy_(branch.effective_weight())
        setattr(new, name, layer)
    return new.eval()

"""补充实验。只为新模板专用字元增加可训练增量，不改写冻结的原始行。"""
import torch
from torch import nn
from torch.nn import functional as F
from arithmetic import TABLE


class InputDelta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer("positions", torch.tensor([TABLE[c] for c in "?/:"], device=base.weight.device))
        self.delta = nn.Parameter(base.weight.new_zeros(3,base.weight.shape[1]))

    def forward(self, ids):
        active = (ids[...,None]==self.positions).to(self.delta.dtype)
        return self.base(ids) + active @ self.delta


class SlashDelta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.delta = nn.Parameter(base.weight.new_zeros(1,base.in_features))

    def forward(self,x):
        j = TABLE["/"]
        return self.base(x)+F.pad(F.linear(x,self.delta),(j,self.base.out_features-1-j))


def attach(net):
    net.embed = InputDelta(net.embed)
    net.readout = SlashDelta(net.readout)
    return net

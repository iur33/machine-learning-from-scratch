"""衔接题。先完成两个单节练习，再运行 python -m labs.check connect。"""
from copy import deepcopy

import torch


def adapt(attention, adapter_type, rank, alpha):
    # 不改原模块。在副本里冻结全部基础参数，用 adapter_type 包装 q 和 v。
    # 返回新模块。adapter_type 的构造接口与 LoRALinear 一致。
    raise NotImplementedError("只有 q.A、q.B、v.A、v.B 可以训练")


@torch.no_grad()
def merged_copy(adapted):
    # 返回只含普通 Linear 的推理副本。重复调用此函数不应让增量叠加。
    raise NotImplementedError("用 effective_weight 合并 q 和 v，保留偏置")

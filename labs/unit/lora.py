"""6.2 手写 LoRA 线性层。在解压目录运行 python -m labs.check lora。"""
import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        # 原层存为 self.base，冻结其权重和偏置。用 self.A、self.B 注册两个参数。
        # rank 是正整数。基础层可能是双精度，两个新增参数应与其设备和类型匹配。
        # A 随机初始化，B 全零。缩放系数命名为 self.scale。
        raise NotImplementedError("保留原层，建立低秩分支")

    def forward(self, x):
        # 支持任意数量的前导轴。不要直接用合并权重实现训练前向。
        raise NotImplementedError("两次小投影，偏置只加一次")

    def effective_weight(self):
        # 返回合并权重张量，保持 self.base 不变。推理时另传偏置。
        raise NotImplementedError("想一想 Linear 把输出单元放在行还是列")

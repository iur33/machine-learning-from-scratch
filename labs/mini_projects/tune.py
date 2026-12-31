"""联调 3 · 在 MiniGPT 的每层注意力和前馈网络上安装低秩分支，对带填充的回答做 SFT。"""
from copy import deepcopy
from torch.nn import functional as F
from labs.unit.heads import split_heads,join_heads
from labs.unit.mask import allowed,masked_attention
from labs.unit.rope import rotary
from labs.unit.lora import LoRALinear
from labs.unit.sft import response_loss


def attach(model,rank,alpha):
    """深拷贝并冻结 MiniGPT。每层 q、v、gate、up、down 都用 LoRALinear 包裹。"""
    raise NotImplementedError("请补全 attach")


def forward(tuned,ids,valid):
    """ids[B,T]，布尔 valid[B,T]，每行有效区间连续，可左填充或右填充。
    在每层显式屏蔽无效查询、键和未来词。返回 [B,T,V]，填充位置输出为零。
    """
    raise NotImplementedError("请补全 forward")


def loss(tuned,ids,valid,target):
    """target 同形，标记尚未移位的回答词元，返回 (按有效词平均的损失, 目标数)。"""
    raise NotImplementedError("请补全 loss")

"""联调 3 · 在 MiniGPT 的每层注意力和前馈网络上安装低秩分支，对带填充的回答做 SFT。"""
from copy import deepcopy
from torch.nn import functional as F
from .heads import split_heads,join_heads
from .mask import allowed,masked_attention
from .rope import rotary
from .lora import LoRALinear
from .sft import response_loss


def attach(model,rank,alpha):
    """深拷贝并冻结 MiniGPT。每层 q、v、gate、up、down 都用 LoRALinear 包裹。"""
    tuned=deepcopy(model).requires_grad_(False)
    for layer in tuned.blocks:
        for name in ("q","v","gate","up","down"):
            setattr(layer,name,LoRALinear(getattr(layer,name),rank,alpha))
    return tuned


def forward(tuned,ids,valid):
    """ids[B,T]，布尔 valid[B,T]，每行有效区间连续，可左填充或右填充。
    在每层显式屏蔽无效查询、键和未来词。返回 [B,T,V]，填充位置输出为零。
    """
    active=valid.unsqueeze(-1)
    x=tuned.embed(ids)*active
    keep=allowed(valid,ids.size(1))
    for layer in tuned.blocks:
        u=layer.n1(x)
        q,k,v=[split_heads(proj(u),layer.heads) for proj in (layer.q,layer.k,layer.v)]
        heads,_=masked_attention(rotary(q),rotary(k),v,keep)
        x=x+layer.o(join_heads(heads))
        z=layer.n2(x)
        x=(x+layer.down(F.silu(layer.gate(z))*layer.up(z)))*active
    return tuned.readout(tuned.final(x))*active


def loss(tuned,ids,valid,target):
    """target 同形，标记尚未移位的回答词元，返回 (按有效词平均的损失, 目标数)。"""
    logits=forward(tuned,ids,valid)
    return response_loss(logits,ids,target,valid)

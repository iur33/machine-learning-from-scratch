"""4.3 统一约定 True 表示允许。失效查询的输出明确置零。"""
import math
import torch


def allowed(valid, nq):
    """valid 为 [B,Tk] 布尔张量，查询是键序列末尾 nq 项。输出 [B,1,nq,Tk]。"""
    raise NotImplementedError("请补全 allowed")


def masked_attention(q, k, v, keep):
    """输入为已拆头张量，keep 可广播到分数。返回加权输出与逐项权重。"""
    raise NotImplementedError("请补全 masked_attention")

"""5.3 教学约定：先温度，再 top-k，重新归一后再 top-p。"""
import torch


def filtered(logits, temperature=1., k=None, p=1.):
    """输入 [B,V] 有限分数。相同分数保留较小编号，返回原词表顺序的概率。"""
    raise NotImplementedError("请补全 filtered")


def beam_step(prefix_logp, next_logp, width):
    """固定长度且没有结束符的单步束扩展。返回父束编号、词编号、累计分数。"""
    raise NotImplementedError("请补全 beam_step")

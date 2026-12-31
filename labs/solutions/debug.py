"""9.4 为一轮在线训练加三条可重复的前置检查。"""
import torch


def stop_mask(response, eos):
    """整数词元 [N,T]，生成不含提示。保留首个结束符及之前的位置，不存在时全保留。"""
    ends = (response == eos).long()
    return (ends.cumsum(1)-ends)==0


def inspect_rollout(prompt_ids, old, replay, keep, group):
    """展平的同题编号 [N] 与 [N,T] 旧、回算 log P 和布尔掩码。拒绝混组、空回答和非有限值，返回最大有效绝对差。"""
    if group < 2 or prompt_ids.numel()%group:
        raise ValueError("组不完整")
    ids = prompt_ids.reshape(-1,group)
    if (ids != ids[:,:1]).any():
        raise ValueError("同题没有连续排列")
    if old.shape!=replay.shape or old.shape!=keep.shape or old.shape[0]!=len(prompt_ids):
        raise ValueError("序列没有逐一对应")
    if not keep.any(1).all():
        raise ValueError("至少一条空回答")
    delta = old[keep] - replay[keep]
    if not torch.isfinite(delta).all():
        raise ValueError("有效位置出现非有限差值")
    return delta.abs().max()

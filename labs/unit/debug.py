"""9.4 为一轮在线训练加三条可重复的前置检查。"""
import torch


def stop_mask(response, eos):
    """整数词元 [N,T]，生成不含提示。保留首个结束符及之前的位置，不存在时全保留。"""
    raise NotImplementedError("请补全 stop_mask")


def inspect_rollout(prompt_ids, old, replay, keep, group):
    """展平的同题编号 [N] 与 [N,T] 旧、回算 log P 和布尔掩码。拒绝混组、空回答和非有限值，返回最大有效绝对差。"""
    raise NotImplementedError("请补全 inspect_rollout")

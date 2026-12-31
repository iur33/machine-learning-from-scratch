"""9.3 逐题比较，保留题目身份和分母。"""
import torch


def flips(before, after):
    """[S,N] 布尔标记。返回 [S,4]，每行依次为改对、改错、都对、都错的题数。"""
    raise NotImplementedError("请补全 flips")


def collapse(policy, ref, beta):
    """[N,2] 优选、拒选整句 log P。返回带系数间隔及双降且间隔上升的逐题标记。"""
    raise NotImplementedError("请补全 collapse")

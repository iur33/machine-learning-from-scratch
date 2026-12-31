"""9.2 双因素消融。传入按相同训练种子顺序排列的四列。"""
import torch


def contrasts(counts, n):
    """counts[S,4] 列顺序为基线、仅甲、仅乙、甲乙同时。每个种子返回三项比例差。"""
    raise NotImplementedError("请补全 contrasts")


def savings(full, adapter):
    """给定两个同单位正数，返回适配方案相对全量方案节省的比例，负数表示增加。"""
    raise NotImplementedError("请补全 savings")

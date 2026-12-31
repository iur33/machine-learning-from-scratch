"""9.2 双因素消融。传入按相同训练种子顺序排列的四列。"""
import torch


def contrasts(counts, n):
    """counts[S,4] 列顺序为基线、仅甲、仅乙、甲乙同时。每个种子返回三项比例差。"""
    if n <= 0 or counts.ndim!=2 or counts.shape[1]!=4 or ((counts<0)|(counts>n)).any():
        raise ValueError("检查四个条件的计数")
    base, a, b, both = (counts.double()/n).unbind(1)
    return torch.stack([a-base,b-base,both-a-b+base], dim=-1)


def savings(full, adapter):
    """给定两个同单位正数，返回适配方案相对全量方案节省的比例，负数表示增加。"""
    if full<=0 or adapter<=0:
        raise ValueError("基准与对照均应为正数")
    return 1-adapter/full

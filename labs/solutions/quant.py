"""6.4 教学用分块量化。显式码表含零，索引尚未压紧到四位。"""
import torch


def encode_blocks(w, size, table):
    """一维浮点权重。逐块按绝对最大值缩放，尾块补零。返回原长索引和逐块尺度。并列取先。"""
    if size < 1 or not w.numel():
        raise ValueError("块长和权重长度必须为正")
    pad = (-w.numel()) % size
    blocks = torch.nn.functional.pad(w, (0, pad)).reshape(-1, size)
    scale = blocks.abs().amax(1)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    unit = blocks / safe[:, None]
    idx = (unit[..., None] - table).abs().argmin(-1)
    return idx.flatten()[:w.numel()], scale


def decode_blocks(index, scale, size, table):
    """由一维码字索引和逐块尺度恢复近似权重，去掉尾部补位。"""
    return table[index] * scale.repeat_interleave(size)[:index.numel()]


def pack4(index):
    """一维索引 0..15，两项一字节，先低后高。奇数个时最后高半字节补 0。"""
    if (index < 0).any() or (index > 15).any():
        raise ValueError("越过四位范围")
    i = torch.nn.functional.pad(index.to(torch.uint8), (0, index.numel() % 2))
    return i[::2] | (i[1::2] << 4)

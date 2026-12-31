"""6.4 教学用分块量化。显式码表含零，索引尚未压紧到四位。"""
import torch


def encode_blocks(w, size, table):
    """一维浮点权重。逐块按绝对最大值缩放，尾块补零。返回原长索引和逐块尺度。并列取先。"""
    raise NotImplementedError("请补全 encode_blocks")


def decode_blocks(index, scale, size, table):
    """由一维码字索引和逐块尺度恢复近似权重，去掉尾部补位。"""
    raise NotImplementedError("请补全 decode_blocks")


def pack4(index):
    """一维索引 0..15，两项一字节，先低后高。奇数个时最后高半字节补 0。"""
    raise NotImplementedError("请补全 pack4")

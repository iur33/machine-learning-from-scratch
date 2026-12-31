"""9.1 先独立写评分器，再与训练代码对照。这里接收已经按第一枚结束符截断的字符串。"""
import re


def key(a, b):
    """验证 0..99 的整数并返回交换不变的元组。"""
    raise NotImplementedError("请补全 key")


def grade(a, b, text):
    """输入两操作数和完整答案字符串，返回 (格式, 步骤, 结果, 全对, 奖励)。"""
    raise NotImplementedError("请补全 grade")

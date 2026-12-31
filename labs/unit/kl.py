"""1.4 教师分布作为目标。概率为零时按支持集定义处理。"""
import torch


def information(p, q):
    """离散概率向量 [C]，返回 H(p)、H(p,q)、KL(p||q)。自然对数，允许无穷大。"""
    raise NotImplementedError("请补全 information")


def distill(student, teacher, temp):
    """[B,C] 学生与教师的分数。返回按样本平均、乘温度平方的教师到学生 KL。"""
    raise NotImplementedError("请补全 distill")

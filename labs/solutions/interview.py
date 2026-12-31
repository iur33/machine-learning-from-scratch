"""9.5 写出可反驳的预算预测。每组同题、独立二元结果，成功率固定。"""
import math


def mixed_groups(budget, group, p):
    """只保留完整的组。返回组数、混合概率、预期混合组数。"""
    if not (budget>0 and group>0 and 0<=p<=1):
        raise ValueError("检查生成条数、组大小和成功概率")
    n = budget//group
    chance = 1-p**group-(1-p)**group
    return n, chance, n*chance


def seed_summary(correct, n):
    """至少两个训练种子，分母一致。返回全对率的均值与种子间样本标准差。"""
    if len(correct)<2 or n<=0 or any(x<0 or x>n for x in correct):
        raise ValueError("检查种子数和正确题数")
    rates = [v/n for v in correct]
    mean = sum(rates)/len(rates)
    sd = math.sqrt(sum((v-mean)**2 for v in rates)/(len(rates)-1))
    return mean, sd

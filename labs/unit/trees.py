"""1.6 一维二分类树桩。样本少时可枚举不同特征值之间的所有候选切点。"""
import torch


def gini(y):
    """非空的 0/1 张量，返回基尼不纯度。"""
    raise NotImplementedError("请补全 gini")


def stump(x,y):
    """输入 [N]，按 <= 切分。返回最佳阈值、加权不纯度下降量和两叶正类比例。并列取较小阈值。"""
    raise NotImplementedError("请补全 stump")


def residual(z,y):
    """二元交叉熵逐样本对 logit 的负梯度，不除以批大小。"""
    raise NotImplementedError("请补全 residual")

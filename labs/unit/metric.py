"""1.5 由混淆矩阵和正负样本对检验二分类器。"""
import torch


def summary(y, scores, cutoff):
    """二元 y[N] 和浮点 scores[N]。达到阈值判正，返回 TP、FP、FN、TN、F1，零分母取 0。"""
    raise NotImplementedError("请补全 summary")


def pair_auc(y, scores):
    """小样本的 AUC，正例得分大于负例得 1，平局得半分。单一类别拒绝。"""
    raise NotImplementedError("请补全 pair_auc")


def check_groups(groups, folds):
    """组号和各行被留作验证的折号。确保每个组只进入一个验证折。"""
    raise NotImplementedError("请补全 check_groups")

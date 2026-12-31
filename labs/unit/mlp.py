"""2.6 小型多分类器。调用者把数据和模型放在同一设备。"""
import math
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def network(d, hidden, classes, p):
    """按 Linear、ReLU、Dropout、Linear 顺序搭建模型，最后输出未归一化分数。"""
    raise NotImplementedError("请补全 network")


def epoch(model, batches, optimizer=None):
    """batches 产出 (x,y)。提供优化器才更新。返回按样本平均损失、准确率两个数。"""
    raise NotImplementedError("请补全 epoch")


def fit(model, train_batches, valid_batches, optimizer, epochs, patience):
    """批次可重复遍历。严格改善验证损失才保存。连续 patience 轮无改善后停止。
    恢复最佳权重，切换为评估态，返回每轮的 (训练损失,验证损失) 和从 1 开始的最佳轮次。
    """
    raise NotImplementedError("请补全 fit")

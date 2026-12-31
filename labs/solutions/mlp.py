"""2.6 小型多分类器。调用者把数据和模型放在同一设备。"""
import math
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def network(d, hidden, classes, p):
    """按 Linear、ReLU、Dropout、Linear 顺序搭建模型，最后输出未归一化分数。"""
    return nn.Sequential(nn.Linear(d,hidden), nn.ReLU(),
                         nn.Dropout(p), nn.Linear(hidden,classes))


def epoch(model, batches, optimizer=None):
    """batches 产出 (x,y)。提供优化器才更新。返回按样本平均损失、准确率两个数。"""
    train = optimizer is not None
    model.train(train)
    total, right, count = 0., 0, 0
    with torch.set_grad_enabled(train):
        for x,y in batches:
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits,y)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item()*len(y)
            right += int((logits.argmax(-1)==y).sum())
            count += len(y)
    if count==0:
        raise ValueError("没有可评估样本")
    return total/count, right/count


def fit(model, train_batches, valid_batches, optimizer, epochs, patience):
    """批次可重复遍历。严格改善验证损失才保存。连续 patience 轮无改善后停止。
    恢复最佳权重，切换为评估态，返回每轮的 (训练损失,验证损失) 和从 1 开始的最佳轮次。
    """
    if epochs<1 or patience<1:
        raise ValueError("轮数必须为正")
    best = float("inf")
    history = []
    for i in range(1,epochs+1):
        tr,_ = epoch(model,train_batches,optimizer)
        va,_ = epoch(model,valid_batches)
        if not math.isfinite(va):
            raise ValueError("验证损失非有限")
        history.append((tr,va))
        if va<best:
            best, best_epoch, saved = va, i, deepcopy(model.state_dict())
        elif i-best_epoch >= patience:
            break
    model.load_state_dict(saved)
    model.eval()
    return history,best_epoch

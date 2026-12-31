"""1.5 由混淆矩阵和正负样本对检验二分类器。"""
import torch


def summary(y, scores, cutoff):
    """二元 y[N] 和浮点 scores[N]。达到阈值判正，返回 TP、FP、FN、TN、F1，零分母取 0。"""
    pred = scores>=cutoff
    truth = y.bool()
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    return tp,fp,fn,tn,2*tp/max(1,2*tp+fp+fn)


def pair_auc(y, scores):
    """小样本的 AUC，正例得分大于负例得 1，平局得半分。单一类别拒绝。"""
    pos=scores[y==1]
    neg=scores[y==0]
    if not pos.numel() or not neg.numel():
        raise ValueError("需要同时有正负样本")
    diff=pos[:,None]-neg[None,:]
    return ((diff>0).double()+.5*(diff==0).double()).mean()


def check_groups(groups, folds):
    """组号和各行被留作验证的折号。确保每个组只进入一个验证折。"""
    if len(groups)!=len(folds):
        raise ValueError("每行需要对应的折号")
    seen={}
    for g,k in zip(groups,folds):
        if seen.setdefault(int(g),int(k))!=int(k):
            raise ValueError("有组在多个验证折中出现")
    return True

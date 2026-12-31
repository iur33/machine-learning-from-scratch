"""1.6 一维二分类树桩。样本少时可枚举不同特征值之间的所有候选切点。"""
import torch


def gini(y):
    """非空的 0/1 张量，返回基尼不纯度。"""
    p=y.double().mean()
    return 2*p*(1-p)


def stump(x,y):
    """输入 [N]，按 <= 切分。返回最佳阈值、加权不纯度下降量和两叶正类比例。并列取较小阈值。"""
    values=x.unique(sorted=True).double()
    if len(values)<2:
        raise ValueError("常数特征没有切点")
    best=None
    for cut in (values[1:]+values[:-1])/2:
        left=x<=cut
        w=left.double().mean()
        gain=gini(y)-w*gini(y[left])-(1-w)*gini(y[~left])
        if best is None or gain>best[1]+1e-12:
            best=cut,gain,y[left].double().mean(),y[~left].double().mean()
    return best


def residual(z,y):
    """二元交叉熵逐样本对 logit 的负梯度，不除以批大小。"""
    return y-z.sigmoid()

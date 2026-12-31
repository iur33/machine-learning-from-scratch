"""1.4 教师分布作为目标。概率为零时按支持集定义处理。"""
import torch


def information(p, q):
    """离散概率向量 [C]，返回 H(p)、H(p,q)、KL(p||q)。自然对数，允许无穷大。"""
    for a in (p,q):
        if a.ndim!=1 or a.shape!=p.shape or (a<0).any() or not torch.isclose(a.sum(),a.new_tensor(1.)):
            raise ValueError("检查两份分布")
    active=p>0
    h=-(p[active]*p[active].log()).sum()
    cross=-(p[active]*q[active].log()).sum()
    return h,cross,cross-h


def distill(student, teacher, temp):
    """[B,C] 学生与教师的分数。返回按样本平均、乘温度平方的教师到学生 KL。"""
    if temp<=0 or student.shape!=teacher.shape:
        raise ValueError("检查温度和类别轴")
    log_q=(student/temp).log_softmax(-1)
    log_p=(teacher.detach()/temp).log_softmax(-1)
    return temp**2 * (log_p.exp()*(log_p-log_q)).sum(-1).mean()

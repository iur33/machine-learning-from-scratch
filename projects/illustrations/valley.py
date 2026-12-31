"""第 2 章的手算表。只用两个标量的二次函数，轨迹不包含任何拟合数据。"""
import json
from math import sqrt


def points(method):
    w = [3.,1.5]
    m = [0.,0.]
    v = [0.,0.]
    rows = [w.copy()]
    for step in range(1,21):
        for j in range(2):
            g = w[j] * [1.,10.][j]
            m[j] = .5*m[j] + .5*g
            v[j] = .75*v[j] + .25*g*g
            d = g
            if method=="Momentum":
                d = m[j]
            if method=="AdamW":
                d = m[j]/(1-.5**step)/(sqrt(v[j]/(1-.75**step))+1e-8) + .1*w[j]
            w[j] -= .18*d
        rows.append(w.copy())
    return rows


if __name__=="__main__":
    print(json.dumps({key:points(key) for key in ["SGD","Momentum","AdamW"]}))

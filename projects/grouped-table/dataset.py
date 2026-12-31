"""自建的重复测量示例。每个虚拟实验组有四次测量。不对应真实设备或人群。"""
from random import Random


def rows():
    rng = Random(2026)
    result = []
    for g in range(160):
        a,b = rng.gauss(0,1),rng.gauss(0,1)
        for _ in range(4):
            u = a + rng.gauss(0,.3)
            v = b + rng.gauss(0,.3)
            z = .6*u - .3*v + 1.4*u*v + rng.gauss(0,.5)
            # 缺失发生在测量后，不拿标签决定缺失与否。
            result.append([g,None if rng.random()<.05 else round(u,7),
                           None if rng.random()<.05 else round(v,7),int(z>0)])
    return result

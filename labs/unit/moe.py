"""5.6 教学用稀疏路由。每个专家都是从 D 到 D 的函数。"""
import torch


def route(x, logits, experts, k):
    """x: [N,D]，logits: [N,E]。返回输出、各专家接收次数、归一化门值。"""
    raise NotImplementedError("请补全 route")

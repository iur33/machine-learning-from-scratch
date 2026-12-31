"""7.1 记录一次行动后的奖励。时间维在最后。"""
import torch


def returns(rewards, terminated, gamma, tail):
    """奖励与真正终止标记 [B,T]，末尾续值 [B]。逆推各位置回报，支持行内拼接完整回合。"""
    if not 0 <= gamma <= 1 or rewards.shape != terminated.shape:
        raise ValueError("检查折扣和终止标记")
    g = tail
    values = []
    for t in reversed(range(rewards.shape[1])):
        next_value = torch.where(terminated[:, t], 0., g)
        g = rewards[:, t] + gamma * next_value
        values.append(g)
    return torch.stack(values[::-1], dim=1)


def path_logp(initial, action, transition):
    """起点概率是标量。后两项是一条路径上各步行动和转移的正概率 [T]，返回轨迹对数概率。"""
    return initial.log() + action.log().sum() + transition.log().sum()

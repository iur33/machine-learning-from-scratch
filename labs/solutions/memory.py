"""6.5 参数状态的静态下界。单位字节，忽略分片取整以外的开销。"""


def adapter_size(layers, d, kv, hidden, rank, mode):
    """每层 Q,O 为 d→d，K,V 为 d→kv。mode 选 qv、qkvo 或 all（再加门控 FFN）。"""
    if mode not in ('qv', 'qkvo', 'all'):
        raise ValueError("未知目标层")
    cost = 2*d + d + kv
    if mode != 'qv':
        cost *= 2
    if mode == 'all':
        cost += 3*(d + hidden)
    return layers * rank * cost


def sharded(states, devices, stage):
    """states = (权重, 梯度, 优化器) 总字节。ZeRO 0..3，每组均分向上取整，返回单卡三项。"""
    if stage not in (0, 1, 2, 3) or devices < 1:
        raise ValueError("检查级别和卡数")
    return tuple((value + devices - 1)//devices if stage >= start else value
                 for value, start in zip(states, (3, 2, 1)))


def kv_bytes(batch, layers, length, groups, head_dim, itemsize):
    """缓存中的组数指 KV 头数。K 与 V 同形，每项占 itemsize 字节。"""
    return 2 * batch * layers * length * groups * head_dim * itemsize

"""6.5 参数状态的静态下界。单位字节，忽略分片取整以外的开销。"""


def adapter_size(layers, d, kv, hidden, rank, mode):
    """每层 Q,O 为 d→d，K,V 为 d→kv。mode 选 qv、qkvo 或 all（再加门控 FFN）。"""
    raise NotImplementedError("请补全 adapter_size")


def sharded(states, devices, stage):
    """states = (权重, 梯度, 优化器) 总字节。ZeRO 0..3，每组均分向上取整，返回单卡三项。"""
    raise NotImplementedError("请补全 sharded")


def kv_bytes(batch, layers, length, groups, head_dim, itemsize):
    """缓存中的组数指 KV 头数。K 与 V 同形，每项占 itemsize 字节。"""
    raise NotImplementedError("请补全 kv_bytes")

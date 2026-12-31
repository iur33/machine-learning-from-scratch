# 6.5　给训练和推理各算一笔显存账

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 6 章　微调与训练系统](../../README.md#chapter-6)　·　[代码](#code-memory)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#memory)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#memory/ide)

建议先读　[6.3 混合精度训练](amp.md)　·　[5.4 KV Cache 与 GQA](cache.md)　·　[6.4 量化、NF4 与 QLoRA](quant.md)

<details>
<summary>本节目录</summary>

- [01　第一步，确定到底在求什么](#units)
- [02　第二步，写出三种训练方案的下界](#states)
- [03　适配器到底有多少参数](#adapter)
- [04　第三步，找峰值发生在哪个时刻](#peak)
- [05　推理时缓存怎么算](#cache)
- [06　两张卡可以怎样分工](#parallel)
- [07　如何验证估算](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

70 亿个参数用 BF16 存，算出来只有 14 GB，为什么一张 24 GB 的卡还没完成第一步更新就报显存不足？把每项的持有者、精度、生命周期列出来，你就能判断应该从参数、序列长度还是优化器入手。

<a name="units"></a>

## 第一步，确定到底在求什么

先问「现在只是读入模型，还是要反传，还是在逐字解码」。然后统一单位。本节十进制 $`1\ \mathrm{GB}=10^9`$ 字节，二进制 $`1\ \mathrm{GiB}=2^{30}`$ 字节。14 GB 约为 13.04 GiB。参数量里的 7B 表示 $`7\times10^9`$ 个数，单项里的 2 B 才是两个字节。

一个张量是若干元素的集合。以权重 $`W\in\mathbb R^{M\times D}`$ 为例，元素数是 $`MD`$。它的梯度与它同形，Adam 的一阶、二阶状态通常也各有 $`MD`$ 项。如果以相同内存为底层存储的视图出现两次，不能重复计费。

| 每个参与更新的参数 | 假设 A | 假设 B | 假设 C |
|---|---:|---:|---:|
| 模型权重 | 2 | 4 | 2 |
| 梯度 | 2 | 4 | 2 |
| 两份 FP32 动量状态 | 8 | 8 | 8 |
| 额外的 FP32 主副本 | 0 | 0 | 4 |
| 合计字节 | 12 | 16 | 16 |

A 是一道明确指定状态类型的估算题。B 是保留 FP32 参数、前向部分算子自动转低精度的常见做法。C 在低精度模型外另存主副本。优化器的实际状态类型由实现决定，不能只听到「BF16 + AdamW」就认定一定是其中一种。

<a name="states"></a>

## 第二步，写出三种训练方案的下界

设冻结前的基座参数总量为 $`P`$，LoRA 分支共 $`A`$ 个新参数，每个可训练参数共用 $`c`$ 字节状态。LoRA 方案假设冻结权重存两字节。先忽略激活、临时缓冲和多卡通信，单独计算参数相关的持久状态。

```math
M_{\text{full}}=cP,\qquad
M_{\text{LoRA}}=2P+cA
```

```math
M_{\text{4-bit}}\approx\lceil P/2\rceil+cA+M_{\text{meta}}
```

最后一式特意把量化尺度和额外信息单列。若有层保持高精度，还要把那些层的四位估算换成实际字节数。冻结参数没有梯度与优化器状态的前提是确实冻结，并清理了旧训练遗留的引用。

取 $`P=7\times10^9,\ A=8\times10^6,\ c=12`$。全参是 84 GB，LoRA 是 $`14+0.096=14.096`$ GB，四位索引加适配器是 $`3.5+0.096=3.596`$ GB，最后一项还没加元数据。改为 $`c=16`$，全参变为 112 GB。LoRA 变成 14.128 GB，前提仍是冻结基座存两字节。

**算出下界已经超卡，可以排除方案。下界装得下，还不能宣布能训练。** 一些优化器第一次更新才创建状态，光测模型加载更会漏掉最大的一笔。

<a name="adapter"></a>

## 适配器到底有多少参数

上面为了方便口算，暂定适配器有八百万个参数。接下来按选中的投影逐层相加，算出计算器里用的 $`A`$。设隐藏宽 $`D`$、每头宽 $`d`$、键值头数 $`H_{kv}`$、前馈中间宽 $`F`$、层数 $`L`$。令 $`U=H_{kv}d`$。本例假设查询头总宽等于 $`D`$，不含偏置，所有目标层使用同一个秩 $`r`$。

| 投影 | 原权重形状，输出在前 | 两个低秩因子的总元素数 |
|---|---|---:|
| 查询、输出各一层 | $`D\times D`$ | 各 $`2Dr`$ |
| 键、值各一层 | $`U\times D`$ | 各 $`(D+U)r`$ |
| 门、上投影各一层 | $`F\times D`$ | 各 $`(D+F)r`$ |
| 下投影 | $`D\times F`$ | $`(D+F)r`$ |

例如只改查询和值，每层为 $`2Dr+(D+U)r`$。全模型把相同结构重复 $`L`$ 次。再把所有注意力投影和三张前馈矩阵都改掉，得到

```math
A_{QV}=Lr(3D+U),\qquad
A_{\rm all}=Lr[2(3D+U)+3(D+F)]
```

以 $`L=32`$ 层、隐藏宽度 $`D=4096`$ 为例。每层有 $`H_{kv}=8`$ 个键值头，每头宽度 $`d=128`$，所以 $`U=8\times128=1024`$。当秩 $`r=8`$ 时，只改 Q、V 共 $`32\times8\times13312=3\,407\,872`$。其中查询分支每层有 $`8(4096+4096)=65\,536`$ 个参数，值分支每层有 $`8(4096+1024)=40\,960`$ 个。两项相加，再乘 32 层，就能复核上面这个数。若模型是 [不同的头宽设计](moe.md#budget)，直接按各个线性层的真实形状求和。

把这 $`3\,407\,872`$ 个可训练参数各按 12 字节计算，得到 $`40\,894\,464`$ 字节，约 0.0409 GB。加上 BF16 冻结基座的 14 GB，得到约 14.041 GB。四位基座只算索引则约为 $`3.5+0.0409=3.5409`$ GB。它们和前面口算结果的差别只来自适配器大小。

<a name="peak"></a>

## 第三步，找峰值发生在哪个时刻

设当前时刻为 $`t`$，持有的训练状态、激活、临时工作区、通信缓冲分别为 $`S_t,A_t,W_t,C_t`$。同时存在的各项相加，再沿时间取最大值。

```math
M_{\rm live}=\max_t(S_t+A_t+W_t+C_t)
```

每一项各自的最大值可能不在同一时间，不能机械地把所有历史峰值相加。框架分配器还可能保留已经空闲的块，设备还有运行时上下文等额外占用。

假设一块激活 $`X`$ 形状为 $`[B,T,D]=[2,4096,4096]`$，BF16 存一份正好 64 MiB。朴素注意力若另存 $`[2,32,4096,4096]`$ 的双字节分数，就要 2 GiB。这只是一个张量。序列加倍，前者翻倍，后者变成四倍。优化注意力内核能避免完整落地平方表，不能把所有激活都消掉。

| 手段 | 省下什么 | 付出的代价与边界 |
|---|---|---|
| 梯度累积 | 用多个小微批代替同等总量的大批，降低单次激活峰值 | 更多次前后向。不同长度要按有效目标数加权 |
| 激活检查点 | 只保留部分段边界张量 | 反传时重算段内前向。随机状态和副作用要一致 |
| 参数冻结 | 避免部分梯度与优化器状态 | 前层要训练时，仍需经过冻结层把梯度传回去 |
| 高效注意力 | 减少显存往返与中间分数表 | 要核对掩码、类型和实际选择的算子 |

这里的检查点指用重算换显存。保存模型文件供中断恢复也常叫检查点，但解决的是另一件事。你可以用 `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)` 明确选择非重入实现，再比较前向与梯度是否保持一致。

<a name="cache"></a>

## 推理时缓存怎么算

生成时主要是模型权重、工作区和每层积累的键值缓存。设同一批 $`B`$ 条序列都已缓存 $`T`$ 个词，每元素 $`s`$ 字节，每层的键和值同形，都是 $`[B,H_{kv},T,d]`$。

```math
M_{\rm KV}=2LBH_{kv}Tds
```

系数 2 分别是 K 与 V。用 7B 档的 32 层、8 个 KV 头、头宽 128、批量 1、长度 2048，每个数按 BF16 的 2 字节算，得到 268435456 字节。除以 $`2^{30}`$ 是 0.25 GiB。保持其他量不变，改成 32 个 KV 头，缓存变成四倍，即 1 GiB。

下面的计算器分成上下两部分。上面比较三种训练方案，用十进制 GB 记账。先核对全参数的 84 GB 和只改查询、值投影的 14.041 GB。下面单独计算生成时保存的键和值，用 GiB 记账。两栏共用 KV 头数这个设置，改动它也会改变值投影的宽度。

<!-- book:widget:memory -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/memory-1.png">
  <img src="../images/figures/memory-1.png" width="100%" alt="图 6.5-1　七十亿参数模型的静态显存估算">
</picture>

**图 6.5-1　七十亿参数模型的静态显存估算。** 全参数按每个参数 12 字节计算，70 亿个参数占 84 GB。LoRA 只更新 Q、V 上的 3,407,872 个参数，连同冻结基座约 14.041 GB。下方 0.250 GiB 是另一项推理缓存估计。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#memory/cache)
<!-- /book -->

两栏对应不同阶段，不能直接相加得到训练峰值。批内长度不同、缓存分页或束搜索复制也会改变实际推理占用。

常规教师强制训练通常关闭生成缓存。在线强化学习则可能在一台机器上同时放生成引擎和训练副本。此时要按时间线核对是否共驻、权重是否复用、生成缓存什么时候释放，不能简单取两者之一。

<a name="parallel"></a>

## 两张卡可以怎样分工

数据并行让各卡处理不同样本，再同步梯度。普通 DDP 每张卡通常各有一整套参数与优化器状态。显存特别紧张时，可以考虑把状态分份。假设 2 张卡，权重、梯度、优化器各占 14、14、56 GB，不考虑对齐、临时聚合和通信。

| 方案 | 单卡权重 | 单卡梯度 | 单卡优化器 | 合计 GB |
|---|---:|---:|---:|---:|
| 复制式数据并行 | 14 | 14 | 56 | 84 |
| ZeRO-1 | 14 | 14 | 28 | 56 |
| ZeRO-2 | 14 | 7 | 28 | 49 |
| ZeRO-3 | 7 | 7 | 28 | 42 |

全分片数据并行（FSDP）的典型做法是把模块的参数分散保存，计算前把各卡的片段聚齐，使用后按配置重新分片，反向再做梯度归约与分发。若把整个网络捆成一个巨大单元，临时聚齐的峰值仍然很高。分得太碎，通信发起次数又会增加。

张量并行把一层内部的大矩阵拆给多卡，例如按输出列切分 $`XW`$，每张卡分别得到一部分特征。流水线并行把连续几层放在不同卡上，微批沿层传递。前者常需要层内通信，后者容易出现某些卡等上下游的空闲时间。选择前先确认卡间带宽和瓶颈。

<!-- book:code:memory -->
<a name="code-memory"></a>

[查看源文件 `memory.py`](../../labs/solutions/memory.py)

```python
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
```

**预期输出 · 仅定义，不打印**

一条序列有 10 个位置，模型有 2 层、每层 2 个键值头，每头宽 4，每个数占 2 字节。kv_bytes 算出键和值合计占 640 字节。
<!-- /book -->

代码把三项按「权重、梯度、优化器」排列，开始分片的级别恰好反过来。为简化练习每组独立向上取整，这是静态账本，无法预测框架的真实峰值。

<a name="practice"></a>

## 如何验证估算

在独占或明确获准的设备上，用固定批量与长度做一次预热，让优化器状态先创建。再分段记录前向、反向、更新时的活跃内存峰值和预留内存。下面的代码用于一段已经准备好的训练函数，不会创建第二个模型。

```python
import torch

def measure_one_update(update):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    update()
    torch.cuda.synchronize()
    return {
        "live_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
    }
```

<!-- book:result -->
**预期输出**

定义函数时不打印。调用时需要 CUDA 和已准备好的更新函数，程序会实际执行一次更新。返回字典中的 live_MiB 是活跃张量的显存峰值，reserved_MiB 是分配器的预留峰值。两项都把字节数除以 1048576 换算成 MiB，具体读数取决于设备和训练过程。
<!-- /book -->

最容易漏看的错误是把预留内存当作仍在被张量使用，或把缓存清理当作释放还有引用的张量。若连续多步的活跃量增长，先查有没有把带计算图的损失或整批输出放进长期列表。

网页里按给定的 12 字节假设做估算。再补完 `labs/unit/memory.py` 并运行 `python -m labs.check memory`。最后根据 [实测微调](ablation.md) 解释，为什么可训练参数减少很多，峰值显存却没有按相同比例缩小。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 70 亿个参数，按每个可训练参数总共 12 字节计算，全参状态占多少十进制 GB？**

- A. 14
- B. 84
- C. 112

<details>
<summary>核对答案与理由</summary>

**B**　70 亿乘 12 字节等于 840 亿字节。14 只算了双字节权重。

</details>

**2. 普通数据并行从 1 卡换为 2 卡，哪项通常仍各自完整保留？**

- A. 模型权重
- B. 本轮全部样本的激活
- C. 所有历史样本

<details>
<summary>核对答案与理由</summary>

**A**　普通数据并行分的是样本。若要分摊权重，需要额外的参数切分策略。

</details>

**3. 查询头 32，键值头 8，其他相同。未经复制的键值缓存用哪个头数？**

- A. 32
- B. 40
- C. 8

<details>
<summary>核对答案与理由</summary>

**C**　各组查询共用 K 与 V，缓存只保存 8 组键值。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-memory"></a>

#### 估算三种参数预算

n 为基座参数数目，p 为适配器参数数目。按每个可训练参数 12 字节、冻结参数 2 字节，返回 [全参, LoRA, 四位基座加适配器] 的字节数。四位索引按整字节向上取整，忽略元数据和激活。

- n · 基座参数数目，非负整数
- p · 适配器参数数目，非负整数

三项字节数。

```python
def solve(n, p):
    # LoRA 的基座冻结，仍需为其权重付费。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#memory/ide/memory)

**小基座**

输入　`[100,2]`

输出　`[1200,224,74]`

LoRA 的基座冻结，仍需为其权重付费。

<details>
<summary>逐步提示</summary>

1. LoRA 的基座冻结，仍需为其权重付费。
2. 四位两个索引共用一字节，末项单独占一字节。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**小基座**

```json
{"input":[100,2],"expected":[1200,224,74]}
```

LoRA 的基座冻结，仍需为其权重付费。

**奇数四位索引**

```json
{"input":[5,1],"expected":[60,22,15]}
```

四位两个索引共用一字节，末项单独占一字节。

**七十亿参数**

```json
{"input":[7000000000,8000000],"expected":[84000000000,14096000000,3596000000]}
```

四位两个索引共用一字节，末项单独占一字节。

**无新参数**

```json
{"input":[8,0],"expected":[96,16,4]}
```

冻结基座只保留权重。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(n, p):
    return [12*n, 2*n+12*p, (n+1)//2+12*p]
```

</details>

**完整手写任务**　补全 [labs/unit/memory.py](../../labs/unit/memory.py)，从 仓库或练习包根目录运行 `python -m labs.check memory`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [ZeRO 原论文](https://arxiv.org/abs/1910.02054) 用于核对三种状态的分片顺序及通信取舍。
- [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/distributed/fsdp.fully_shard.html) 说明参数组、聚合时机和重新分片。
- [PyTorch 激活检查点](https://docs.pytorch.org/docs/stable/utils/checkpoint.html) 与 [CUDA 内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) 分别支撑重算和内存统计的边界。
- [QLoRA](https://arxiv.org/abs/2305.14314) 用于检查四位索引之外的尺度。上面的两种模型配置都是估算题，不代表某个产品的实际占用。

<!-- book:footer -->
---

← 上一节 [6.4 量化、NF4 与 QLoRA](quant.md)　·　[全书目录](../../README.md#contents)　·　下一节 [7.1 MDP 与折扣回报](mdp.md) →
<!-- /book -->

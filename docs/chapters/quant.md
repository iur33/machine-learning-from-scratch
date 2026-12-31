# 6.4　从分块量化到 QLoRA

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 6 章　微调与训练系统](../../README.md#chapter-6)　·　[代码](#code-quant)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#quant)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#quant/ide)

建议先读　[6.3 混合精度训练](amp.md)　·　[6.2 LoRA](lora.md)

<details>
<summary>本节目录</summary>

- [01　先把「四位」想成一个货架编号](#codebook)
- [02　为什么要让相邻权重共享尺度](#block)
- [03　NF4 把档位放在哪里](#nf4)
- [04　QLoRA 的梯度从哪里经过](#gradient)
- [05　再压缩尺度与应对峰值](#double)
- [06　写一个能来回转换的压缩器](#code)
- [07　静默错误与验收](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

假设你只想训练几百万个新参数，原模型几十亿个权重已经全部冻结。显存里最大的一项可能仍是那些从来不更新的数字。能不能把它们存得更小，计算时再按需读出来？先看一个大权重怎样改变旁边几个小权重的命运。

<a name="codebook"></a>

## 先把「四位」想成一个货架编号

4 个二进制位能写出 $`2^4=16`$ 个不同编号。编号 3 对应多大的权重，取决于事先约定的**码表**，也就是一份「按编号查数值」的数组。量化把连续的选择压缩到有限档位，反量化把编号查回近似数值。原来的尾数通常已经丢了。

先做一个能用纸笔复核的版本。码表只有五档 $`C=(-1,-0.5,0,0.5,1)`$。一块权重 $`w=(-2,-0.7,0.1,1.8)`$，先取这块的绝对最大值 $`s=2`$，分别除以 2 把数放在 $`[-1,1]`$，再选择最近的档。若恰好一样近，本节选靠前的编号。

| 原值 $`w_i`$ | 归一化 $`u_i`$ | 最近档编号 $`q_i`$ | 查表 $`C_{q_i}`$ | 还原 $`\hat w_i`$ |
|---:|---:|---:|---:|---:|
| −2 | −1 | 0 | −1 | −2 |
| −0.7 | −0.35 | 1 | −0.5 | −1 |
| 0.1 | 0.05 | 2 | 0 | 0 |
| 1.8 | 0.9 | 4 | 1 | 2 |

一般地，块 $`b`$ 中的权重共享一个正的缩放系数，常称为尺度。将编号从 0 开始计数，令 $`b(i)=\lfloor i/K\rfloor`$，$`K`$ 为每块最多容纳的权重数。

```math
s_b=\max_{i:b(i)=b}|w_i|,\qquad
u_i=w_i/s_{b(i)}
```

```math
q_i=\arg\min_j |u_i-C_j|,\qquad
\hat w_i=s_{b(i)}C_{q_i}
```

全零块要单独处理。令它的归一化值全为 0，保存尺度 0，解码就仍然为 0。上面一块的均方误差为 $`(0+0.09+0.01+0.04)/4=0.035`$。这只是权重重建误差，下一步还要看它会怎样影响输出。

<a name="block"></a>

## 为什么要让相邻权重共享尺度

把一个 20 放到上面那四个权重的同一块里。尺度从 2 变成了 20，码表还原出的五档变成 $`-20,-10,0,10,20`$。前四项现在都离 0 最近。原先可以精确表示的 $`-2`$ 也消失了。

缩小块可以减小一个离群值的影响范围，但每多一块就多一个尺度。假设每个权重用 4 位索引，每块额外保留一个 FP32 尺度，整张矩阵的元素数 $`P`$ 能被 $`K`$ 整除。每个权重分摊的位数为

```math
\frac{4P+32P/K}{P}=4+\frac{32}{K}
```

当 $`K=64`$，实际是 4.5 位。$`K=8`$ 时变成 8 位。以上没算尾块填充、码表、对齐和其他高精度层。把注意力放回重建误差。下图换成八个数，用五档教学码表 $`[-1,-0.5,0,0.5,1]`$，索引从 0 开始。初始时分两块，每块四个数。前四个数的最大绝对值是 1，后四个是 5。沿着原值 $`-1`$ 那一列往下读，先除以本块尺度 5 得 $`-0.2`$。最近的档位是 0，索引为 2，乘回尺度后仍是 0。

<!-- book:widget:quant -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/quant-1.png">
  <img src="../images/figures/quant-1.png" width="100%" alt="图 6.4-1　分块量化如何限制离群值的影响">
</picture>

**图 6.4-1　分块量化如何限制离群值的影响。** 每四个数共用一个尺度。右半块的 5 把本块尺度拉大，−1 被还原成 0，左半块仍按尺度 1 处理。这张图使用教学用的五档码表，与 NF4 的实际码表有区别。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#quant/block)
<!-- /book -->

试着只跟踪第四个权重 1。切成一块，把最后一项从 2 调到 5。原来 $`1/2=0.5`$，能精确还原成 1。现在 $`1/5=0.2`$，最近的档位变成 0。再改回两块，第四个权重只用左半块的尺度，两次都能还原成 1。大数影响了哪些小数，取决于它们是否共用尺度。

最后回到本节开头的四个权重 $`[-2,-0.7,0.1,1.8]`$。令输入为行向量 $`x=(1,2,3,4)`$，权重为一个输出神经元的一行。用原权重和重建值各算一次。

```math
xw^\top=-2-1.4+0.3+7.2=4.1
```

```math
x\hat w^\top=-2-2+0+8=4
```

输出差 $`-0.1`$。若输入换成 $`(0,10,0,0)`$，就只会放大第二个分量的误差，输出差为 $`-3`$。从一般式 $`x(\hat W-W)^\top`$ 看，**同样的权重误差，在不同数据上会有不同后果**。因此还要在任务验证集上比较。

<a name="nf4"></a>

## NF4 把档位放在哪里

均匀量化把相邻档位放得一样远。若一大批权重集中在零附近，两个尾部很少有权重，那些最常用的档反而分得不够细。NormalFloat 4（NF4）借用了正态分布的分位数，让中心附近拥有更密的代表值。

这里出现的是连续随机变量。设 $`Z`$ 服从标准正态分布，密度是钟形曲线的高度，某个区间的概率是曲线下的面积。分布函数 $`F(z)=P(Z\le z)`$ 给出左侧面积，分位函数 $`F^{-1}(p)`$ 把面积反查成横坐标。我们在选码表，没有拿观测数据估计模型参数。

```math
P\left(F^{-1}(a)\lt{} Z\le F^{-1}(b)\right)=b-a
```

例如从 0.45 分位走到 0.55 分位，横坐标约从 $`-0.126`$ 走到 $`0.126`$。从 0.85 走到 0.95 分位，横坐标约从 $`1.036`$ 走到 $`1.645`$。同样覆盖 10% 的概率，第二段宽得多。这就是「概率上均匀」如何得到「数轴上不均匀」。

QLoRA 论文还处理了端点、缩放和精确表示零的需求。16 是偶数，若直接用八对正负档，零没有独立位置。实际 NF4 会调整两侧档位并保留零。上图的五档只用于观察分块和误差，不能拿它的数字报告 NF4 精度。权重经分块最大值缩放后也不必严格服从正态分布。

<a name="gradient"></a>

## QLoRA 的梯度从哪里经过

拿出 [LoRA 的同一套方向](lora.md#rank)，一批输入按行放，基座权重按 PyTorch 的输出行存放。令 $`\gamma=\alpha/r`$。把冻结的基座压缩后，再按需反量化为 $`\hat W`$。可训练参数仍是 $`A,B`$。

| 张量 | 形状 | 参加哪一步 |
|---|---|---|
| $`X`$ | $`N\times D`$ | 所有输入位置 |
| $`\hat W`$ | $`M\times D`$ | 反量化后的等效基座 |
| $`A,B`$ | $`r\times D`$ 与 $`M\times r`$ | 先压到 $`r`$ 维，再映回输出 |
| $`Y,G`$ | $`N\times M`$ | 输出与其上游梯度 |

```math
Y=X\hat W^\top+\gamma(XA^\top)B^\top
```

对输入做微小变化，基座和分支都使用了这份输入。按线性层规则，两个方向的梯度相加。

```math
\nabla_X L=G\hat W+\gamma(GB)A
```

其中 $`(N,M)(M,D)`$ 与 $`(N,M)(M,r)(r,D)`$ 都给出 $`(N,D)`$。基座没有优化器状态，反传仍需要它来把信号送给前层。若粗暴地用 `no_grad()` 包住整个基座前向，可能截断这条输入梯度。固定基座参数与切断计算图是两件不同的事。

```math
\nabla_B L=\gamma G^\top(XA^\top),\qquad
\nabla_A L=\gamma(GB)^\top X
```

把 $`\hat W`$ 看成常数就能得到这两条式子。训练常用较高精度完成矩阵乘法和分支更新，存储四位与乘法也用四位没有必然关系。实现可以按小块解码，未必在显存里同时展开整个模型。

<a name="double"></a>

## 再压缩尺度与应对峰值

第一层量化每 64 个权重存一个 32 位尺度。双重量化把尺度本身也分组压缩。按论文的近似账法，一级尺度取 8 位，每 256 个一级尺度共享一个 32 位二级尺度。先忽略整体中心值等固定开销。

```math
\frac{8}{64}+\frac{32}{64\times256}
\approx0.127
```

原来的 $`32/64=0.5`$ 位变为约 $`0.127`$ 位，省下约 $`0.373`$ **位**每参数。若正好有 70 亿个权重适用，节省约 $`0.326`$ 十进制 GB。每参数仍有那 4 位索引。这项技术压缩的是额外信息。

QLoRA 论文的分页优化器还利用统一内存在设备和主机间迁移页面，缓解偶发显存峰值。传输有代价。遇到某一步突然变慢，要同时看序列长度、内存压力和传输活动。不能仅凭四位这个标签预言吞吐。

<a name="code"></a>

## 写一个能来回转换的压缩器

<!-- book:code:quant -->
<a name="code-quant"></a>

[查看源文件 `quant.py`](../../labs/solutions/quant.py)

```python
"""6.4 教学用分块量化。显式码表含零，索引尚未压紧到四位。"""
import torch


def encode_blocks(w, size, table):
    """一维浮点权重。逐块按绝对最大值缩放，尾块补零。返回原长索引和逐块尺度。并列取先。"""
    if size < 1 or not w.numel():
        raise ValueError("块长和权重长度必须为正")
    pad = (-w.numel()) % size
    blocks = torch.nn.functional.pad(w, (0, pad)).reshape(-1, size)
    scale = blocks.abs().amax(1)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    unit = blocks / safe[:, None]
    idx = (unit[..., None] - table).abs().argmin(-1)
    return idx.flatten()[:w.numel()], scale


def decode_blocks(index, scale, size, table):
    """由一维码字索引和逐块尺度恢复近似权重，去掉尾部补位。"""
    return table[index] * scale.repeat_interleave(size)[:index.numel()]


def pack4(index):
    """一维索引 0..15，两项一字节，先低后高。奇数个时最后高半字节补 0。"""
    if (index < 0).any() or (index > 15).any():
        raise ValueError("越过四位范围")
    i = torch.nn.functional.pad(index.to(torch.uint8), (0, index.numel() % 2))
    return i[::2] | (i[1::2] << 4)
```
<!-- /book -->

`blocks` 是「块数 × 块长」，`safe[:, None]` 每行只有一个尺度。临时差值张量多出一个码表轴，`argmin(-1)` 沿候选值挑编号。这个教学写法很直观，实际处理几十亿参数要分批或使用专门内核，避免建立巨大的三维差值表。

索引装进 `int64` 张量还没有压缩。`pack4` 把偶数位置的索引放在一个字节的低四位，奇数位置放在高四位。例如先存 1 再存 2，得到 $`1+16\times2=33`$。这是练习约定，不能凭这个顺序直接读某个库的权重文件。

<a name="practice"></a>

## 静默错误与验收

常见错法是用有符号的小整数直接代替码表的数值，或者只把模型转成低精度却误报成四位存储。核对时同时打印实际张量占用的字节、解码后的前三个权重以及固定输入下的输出差。

网页题负责恢复最后一个不完整块。下载后填 `labs/unit/quant.py`，运行 `python -m labs.check quant`。手算全零块、正好在两档中间的权重、奇数个索引。再解释把 LoRA 合并进反量化权重后重新量化，为什么不保证与原分支逐位一致。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 一个块的所有值为零，怎样处理绝对最大值为零？**

- A. 不做检查，直接除
- B. 归一化使用安全分母，保存真实零尺度
- C. 用上一块的索引代替

<details>
<summary>核对答案与理由</summary>

**B**　原值全为零，应保留这个事实。安全分母只用于避免除零。

</details>

**2. 每 64 个四位权重配 1 个 32 位尺度，未双重量化时平均多少位？**

- A. 4.5
- B. 4.0
- C. 8.0

<details>
<summary>核对答案与理由</summary>

**A**　每个权重分摊 32/64 位，再加自己的 4 位索引。

</details>

**3. 冻结基座，前层仍需训练，能把整个基座矩阵乘法的输入梯度也切掉吗？**

- A. 可以，只需训练分支
- B. 可以，低精度没有梯度
- C. 通常不行，还需要基座传给输入的信号

<details>
<summary>核对答案与理由</summary>

**C**　输入影响两条路径。切断其中一条会改变前层收到的总梯度。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-quant"></a>

#### 分块反量化

索引表按一维展平，每 size 项共用一个尺度，末块可不满。查码表并乘块尺度，返回还原值。不要把索引本身当成数值。

- codes · 非负码字编号列表
- table · 码表，长度 1 到 16
- scales · 每块一个非负尺度
- size · 块长，正整数

与 codes 等长的浮点列表。

```python
def solve(codes, table, scales, size):
    # 一个块内共用相同的乘数。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#quant/ide/quant)

**末块不满**

输入　`[[0,2,3],[-1,-0.25,0,1],[4,3],2]`

输出　`[-4,0,3]`

第 3 项使用第二个尺度。

<details>
<summary>逐步提示</summary>

1. 一个块内共用相同的乘数。
2. 用元素位置整除块长得到块编号。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**末块不满**

```json
{"input":[[0,2,3],[-1,-0.25,0,1],[4,3],2],"expected":[-4,0,3]}
```

第 3 项使用第二个尺度。

**非均匀码表**

```json
{"input":[[1,3,2,0],[-1,-0.1,0.4,1],[2,5],2],"expected":[-0.2,2,2,-5]}
```

先查表，再乘尺度。

**全零块**

```json
{"input":[[3,2,3,1],[-1,0,0.3,1],[0,1],3],"expected":[0,0,0,0]}
```

尺度为 0 时整块重建为 0。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(codes, table, scales, size):
    return [table[c]*scales[i//size] for i,c in enumerate(codes)]
```

</details>

**完整手写任务**　补全 [labs/unit/quant.py](../../labs/unit/quant.py)，从 仓库或练习包根目录运行 `python -m labs.check quant`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [QLoRA 原论文，第 3 节](https://arxiv.org/abs/2305.14314) 是 NF4、双重量化的比例和分页优化器的依据。
- [Transformers 的 bitsandbytes 说明](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) 用来区分四位量化类型、计算类型和嵌套量化选项。
- [PEFT 量化训练指南](https://huggingface.co/docs/peft/en/developer_guides/quantization) 用来核查低位基座训练准备和目标层。第 9 章实测使用普通 LoRA，没有把本节的估计当作四位训练成绩。

<!-- book:footer -->
---

← 上一节 [6.3 混合精度训练](amp.md)　·　[全书目录](../../README.md#contents)　·　下一节 [6.5 显存预算与并行](memory.md) →
<!-- /book -->

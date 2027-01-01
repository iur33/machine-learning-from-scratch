# 4.6　FlashAttention 与分块计算

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 4 章　构建 Transformer](../../README.md#chapter-4)　·　[代码](#code-flash)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#flash)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#flash/ide)

建议先读　[4.1 Self-Attention](attention.md)　·　[4.3 因果与填充掩码](mask.md)

<details>
<summary>本节目录</summary>

- [01　先算一张注意力表有多大](#space)
- [02　一个查询只需要保留什么](#invariant)
- [03　新的最大值出现了](#merge)
- [04　亲手跟一次分数超过一千的计算](#numbers)
- [05　从一行扩展到两个方向的分块](#tiles)
- [06　在 PyTorch 里复现实质运算](#torch)
- [07　从三个角度检查“等价”](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

如果一个查询要读完所有键，能不能每次只读一小块，读完就把这块分数丢掉？最大的困难在于，后面可能出现一个更大的分数。已经算过的指数该如何换到新的尺度上？

<a name="space"></a>

## 先算一张注意力表有多大

这里的核函数指 GPU 上执行的程序。把数据从大容量显存搬到片上小块存储也耗时，所以即使乘法次数没少，减少往返仍有价值。

看标准多头注意力的表达式。为方便比较，设每头的查询、键和值宽度都是 $`d`$，序列长度为 $`T`$。忽略偏置和掩码，考虑一次前向。

```math
S=QK^\top/\sqrt d,\qquad
P={\mathrm{softmax}}_{-1}(S),\qquad
O=PV.
```

| 对象 | 形状 | 元素数 |
|---|---|---|
| 任意一份 $`Q,K,V`$ | $`B\times H\times T\times d`$ | $`BHTd`$ |
| 一张完整分数表 $`S`$ | $`B\times H\times T\times T`$ | $`BHT^2`$ |
| 每行一个最大值 | $`B\times H\times T`$ | $`BHT`$ |
| 最终输出 | $`B\times H\times T\times d`$ | $`BHTd`$ |

取 $`B=1,H=32,T=8192,d=128`$。若分数每个占 2 字节，仅一份 $`S`$ 就要

```math
32\times8192^2\times2=4\,294\,967\,296\ \mathrm{bytes}
=4\ \mathrm{GiB}.
```

同样精度的一份查询只要 $`32\times8192\times128\times2=64`$ MiB。两者之比是 $`T/d=64`$。这只是某个中间张量的裸大小，完整训练还涉及梯度、参数、缓存和分配器开销。若核函数没有保存完整分数表，这 4 GiB 就没有实际分配出来。

问题还包括带宽。GPU 的大容量显存可以存放许多矩阵，计算单元附近的小块高速存储则更适合反复读写。把完整 $`S`$ 写回显存，取出做 Softmax，再把 $`P`$ 写回和读出，会搬运大量只在中途需要的数。FlashAttention 的关键思路是安排好读写顺序，在靠近计算单元的地方完成分块计算。

<a name="invariant"></a>

## 一个查询只需要保留什么

直接求 $`e^{1000}`$ 会溢出。分子分母同乘 $`e^{-m}`$ 后结果不变。每行保存最大值 m、平移后的权重总和和加权值总和，就能接着读下一块。

先把批量和头固定住，再把查询位置固定住。第 $`j`$ 个键的打分是标量 $`s_j`$，值 $`v_j`$ 是宽度 $`d_v`$ 的行向量。对已读到的位置集合 $`A`$，记录三样东西。

```math
m_A=\max_{j\in A}s_j,\qquad
\ell_A=\sum_{j\in A}e^{s_j-m_A}.
```

```math
u_A=\sum_{j\in A}e^{s_j-m_A}v_j,\qquad
o_A=u_A/\ell_A.
```

$`m_A`$ 是到目前为止最大的分数，$`\ell_A`$ 是减去这个最大值后的分母，$`u_A`$ 是还没除分母的加权向量。把分子、分母同时乘回 $`e^{m_A}`$ 就能恢复原始 Softmax 的加权平均。数值计算时不实际乘回去。

假设只保存当前输出 $`o_A`$。两个块的平均值恰好都是 3，一个块有很大的总权重，另一个块的总权重却极小。遇到一个新值 10 时，它对两个平均值应该有不同的影响。平均值本身无法告诉你旧块的权重有多少，所以需要保存分母或等价的信息。

<a name="merge"></a>

## 新的最大值出现了

现在读到另一块 $`B'`$，新最大值记为 $`m'=\max(m_A,\max_{j\in B'}s_j)`$。对每个旧位置，把原来的指数拆开。

```math
e^{s_j-m'}=e^{s_j-m_A}\cdot e^{m_A-m'}.
```

第二项对旧块中所有位置都相同，因此可以从求和里提出来。令 $`r=e^{m_A-m'}`$，有 $`0\le r\le1`$。新分母和新分子分别为

```math
\ell'=r\ell_A+\sum_{j\in B'}e^{s_j-m'},\qquad
u'=ru_A+\sum_{j\in B'}e^{s_j-m'}v_j.
```

只要前一块记录的三个量正确，按这两式更新就能得到新范围上的三个量。起始状态取 $`m=-\infty,\ell=0,u=0`$，遇到第一个有限分数时旧贡献系数为 0。处理完最后一个块，再把分子除以分母。

旧项满足 $`e^{s_j-m'}v_j=e^{m-m'}e^{s_j-m}v_j`$。逐项求和时公共因子可提出，旧分子整体乘一次即可，分母同理。

> 最大值是指数计算的共同基准。基准变化时，旧分母和旧加权和必须一起换算。只修正其中一项，输出的量纲就不再一致。

<a name="numbers"></a>

## 亲手跟一次分数超过一千的计算

给一个查询准备四个键，各自的分数为 $`[1000,1001,999,1003]`$，对应的值为 $`[2,4,8,1]`$。为方便手算，每个值只有一个数，每次读取一对分数和值。先算前两次。

第一次只有分数 1000，减自己得到 0，所以 $`m=1000,\ell=1,u=2`$。第二次读到 1001，旧贡献乘 $`e^{-1}\approx0.367879`$，新项的权重为 $`e^{1001-1001}=1`$。

这里要区分指数和权重。新最大值对应的指数是零，取指数函数后权重为 1，旧权重统一缩小到原来的约 36.8%。

```math
\ell_2=e^{-1}+1,\qquad
u_2=2e^{-1}+4,\qquad o_2\approx3.46212.
```

第一张小卡上的 1000 是决定权重的分数，2 才是要被加权的内容。读完第一项时还没有旧贡献。再读下一项，核对旧贡献系数、分母和分子能否分别对上 0.3679、1.3679 和 4.7358。

<!-- book:widget:flash -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/flash-1.png">
  <img src="../images/figures/flash-1.png" width="100%" alt="图 4.6-1　分块计算注意力时保留的三个量">
</picture>

**图 4.6-1　分块计算注意力时保留的三个量。** 读完第一项，最大分数为 1000，分母为 1，分子为 2。读到 1001 时，旧分子、分母都要乘以 exp(−1)，才能和按新最大值计算的项相加。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#flash/numbers)
<!-- /book -->

第三项 999 小于当前最大值，旧贡献系数为 1，新项权重为 $`e^{-2}`$。第四项 1003 又刷新最大值，将之前全部统计量乘 $`e^{-2}`$。这里的第二个 $`e^{-2}`$ 来自 $`1001-1003`$，和刚才的新项权重恰好相同。

| 已读项数 | 最大值 | 分母 | 加权和 | 暂时的输出 |
|---|---|---|---|---|
| 1 | 1000 | 1.0000 | 2.0000 | 2.0000 |
| 2 | 1001 | 1.3679 | 4.7358 | 3.4621 |
| 3 | 1001 | 1.5032 | 5.8184 | 3.8707 |
| 4 | 1003 | 1.2034 | 1.7874 | 1.4853 |

再从头用整行最大值 1003 算一次，分母是 $`e^{-3}+e^{-2}+e^{-4}+1`$，分子是 $`2e^{-3}+4e^{-2}+8e^{-4}+1`$。两条路线应在舍入误差内一致。若忘记缩放旧分母，最后会把很早的分数当成同样有分量的分数。

<a name="tiles"></a>

## 从一行扩展到两个方向的分块

让当前查询块含 $`b_q`$ 个位置，键值块含 $`b_k`$ 个位置。每次读取 $`Q_i`$、$`K_j`$ 和 $`V_j`$，局部打分块只需 $`b_q\times b_k`$。每行分别有一个最大值和一个分母，所以它们的形状都是 $`b_q\times1`$。旧贡献系数沿输出特征轴广播，分子形状为 $`b_q\times d_v`$。

```math
[b_q,b_k]\ [b_k,d_v]\longrightarrow[b_q,d_v].
```

如果做因果注意力，位于未来的整个块可以跳过。跨过对角线的块只屏蔽其中一部分。某一行暂时还没有读到有效键时，不能直接算 $`-\infty-(-\infty)`$。应保留未初始化状态，等遇到合法分数后再更新。若读完全部块仍没有合法键，按 [4.3 的空行约定](mask.md#empty) 单独处理。

查询块 `[bq,d]` 乘转置键块 `[d,bk]` 得 `[bq,bk]`。每行最大值保留为 `[bq,1]`，才能从该行每个分数中减去同一个数。

反向传播需要概率时，可以利用保存的逐行归一化常数恢复某一局部概率。对于非空行，令 $`L_i=m_i+\log\ell_i`$，有 $`P_{ij}=\exp(S_{ij}-L_i)`$。这样可以在反向重新计算小块的分数与概率，用额外计算换取更少的显存读写。

取对数得 $`\ln P_{ij}=S_{ij}-m_i-\ln\ell_i`$。存下 $`m_i+\ln\ell_i`$，反传时只需重算当前块的分数，减去这列数再取指数。

<a name="torch"></a>

## 在 PyTorch 里复现实质运算

<!-- book:code:flash -->
<a name="code-flash"></a>

[查看源文件 `flash.py`](../../labs/solutions/flash.py)

```python
"""4.6 用普通张量复现分块归一化的数学原理。此实现不包含 GPU 内核。"""
import math
import torch


def online_attention(q, k, v, chunk):
    """最后两轴为位置、特征。无掩码。沿键位置分块，返回与朴素注意力相同的输出。"""
    if chunk <= 0 or k.size(-2) == 0 or k.size(-2) != v.size(-2):
        raise ValueError("请检查分块大小和键值长度")
    m = q.new_full((*q.shape[:-1], 1), -torch.inf)
    den = torch.zeros_like(m)
    num = q.new_zeros((*q.shape[:-1], v.size(-1)))
    for kb, vb in zip(k.split(chunk, -2), v.split(chunk, -2)):
        s = q @ kb.transpose(-2, -1) / math.sqrt(q.size(-1))
        new = torch.maximum(m, s.amax(-1, keepdim=True))
        scale = (m - new).exp()
        exp = (s - new).exp()
        den = den * scale + exp.sum(-1, keepdim=True)
        num = num * scale + exp @ vb
        m = new
    return num / den
```

**预期输出 · 仅定义，不打印**

一个查询对两个键的分数相同，值向量分别为 [2,0] 和 [0,4]。即使每块只有一个键，online_attention 也会给出平均值 [1,2]。
<!-- /book -->

`split(chunk, -2)` 沿键和位置对应的轴切分，最后一块可以短一些。`amax(-1, keepdim=True)` 保留单例维，使每个查询的旧统计量能独立重标。`num` 最后一个维度取值向量宽度，查询宽度不一定与它相同。

`q.new_zeros` 继承设备和类型。`(*q.shape[:-1],1)` 把末轴改成 1。块分数 `[B,H,Tq,bk]` 用 `amax` 沿末轴取最大值，`maximum` 再逐项比较新旧最大值。

这里编写的是数学核对程序。它保留了所有查询，只把键值分块，循环中仍会发起多次框架操作。若让自动微分记录每个中间块，反向需要的内存还可能很大。真正的 FlashAttention 还要考虑块大小、并行调度、片上存储和反向重算。不要拿这段 Python 循环的运行时间推断优化内核的表现。

启用求导后，循环里每块的中间量可能都被保留到反传。仅验证前向分块，不能推断训练峰值也同样下降。

在正常项目中，`F.scaled_dot_product_attention` 可以让框架根据设备、输入类型和约束选择实现。是否用了某个内核，需要在目标环境中确认。即使使用精确注意力算法，浮点加法顺序改变也可能产生微小的数值差异。

<a name="practice"></a>

## 从三个角度检查“等价”

1. **算法。** 把一行切成 1、3、7 个一组，增加最后一块不足长度的情况。输出应与整行计算相符。
2. **梯度。** 给输出乘上不均匀的探针求和，分别对查询、键和值求导。只看前向容易漏掉错误的梯度截断。
3. **资源。** 序列长度翻倍，显式分数表元素数变为四倍。分块主要减少中间读写和存储，对一般稠密注意力仍要计算所有允许的查询键配对，算术量仍随长度平方增长。

取 `g = torch.randn_like(out)`，对两种实现分别计算 `(out*g).sum()` 再反传。共用 g 并清空旧梯度，逐项比较查询、键和值的梯度。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 新块最大值比旧最大值高 2。旧分母和旧分子应怎样变化？**

- A. 只给分母加 2
- B. 都乘 exp(−2)
- C. 都乘 exp(2)

<details>
<summary>核对答案与理由</summary>

**B**　旧指数从 exp(s−m) 变成 exp(s−m−2)，每项都需要乘相同的系数。

</details>

**2. 如果所有值向量都相同，只要有合法键，最终输出是什么？**

- A. 由最大分数决定
- B. 分块大小越大结果越大
- C. 这个相同的值向量

<details>
<summary>核对答案与理由</summary>

**C**　分子等于共同的值向量乘分母。这条恒等式适合检查重标是否一致。

</details>

**3. 一般稠密注意力使用分块后，查询键配对数变成线性了吗？**

- A. 没有，变化的重点是中间存储与读写
- B. 是，每个词只看一个块
- C. 只和头宽相关

<details>
<summary>核对答案与理由</summary>

**A**　每个查询仍需要读所有合法键，只是分块后不必同时物化完整概率表。

</details>
<!-- /book -->

网页先写一个标量值的流式加权平均，再在 `labs/unit/flash.py` 实现带批量和多头的版本。运行 `python -m labs.check flash`。若只有块宽大于序列长度时能通过，优先检查刷新最大值时的两处乘法。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-flash"></a>

#### 流式计算注意力输出

按顺序读取每对标量分数和值，计算稳定的 Softmax 加权平均。尝试只保留最大值、分母、分子三个状态。样例能检查结果，额外空间请自行检查。

- scores　非空分数列表。
- values　同样长度的标量值列表。

每个前缀的加权平均值列表，包括读完第一个元素的结果。

```python
import math

def solve(scores, values):
    # 第一个元素的输出就是它自己的值。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#flash/ide/flash)

**递增大分数**

输入　`[[1000,1001],[2,4]]`

输出　`[2,3.4621171572600096]`

先减最大值再求指数。

<details>
<summary>逐步提示</summary>

1. 第一个元素的输出就是它自己的值。
2. 每当最大值变大，都要对旧分子和旧分母乘以相同的缩放系数。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**递增大分数**

```json
{"input":[[1000,1001],[2,4]],"expected":[2,3.4621171572600096]}
```

先减最大值再求指数。

**相同分数**

```json
{"input":[[2,2,2],[0,4,-1]],"expected":[0,2,1]}
```

同分时退化成累积平均。

**新旧交替**

```json
{"input":[[0,-0.6931471805599453,0.6931471805599453],[1,4,2]],"expected":[1,2,2]}
```

旧项和新项都要换到相同基准。

**低分干扰**

```json
{"input":[[0,-1000],[1,100]],"expected":[1,1]}
```

第二项指数下溢到零，不影响答案。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(scores, values):
    m = scores[0]
    den = num = 0.0
    out = []
    for s, v in zip(scores, values):
        new = max(m, s)
        ratio = math.exp(m - new)
        weight = math.exp(s - new)
        num = num * ratio + weight * v
        den = den * ratio + weight
        m = new
        out.append(num / den)
    return out
```

</details>

**完整手写任务**　补全 [labs/unit/flash.py](../../labs/unit/flash.py)，从 仓库或练习包根目录运行 `python -m labs.check flash`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [FlashAttention，算法 1 和定理 1](https://arxiv.org/pdf/2205.14135#page=5) 给出分块、归一化和读写分析。本节使用未归一化分子来推导。
- [FlashAttention-2，§3](https://arxiv.org/pdf/2307.08691) 讨论减少非矩阵乘法运算和调整并行方式。这里没有复刻 GPU 内核。
- [PyTorch 缩放点积注意力接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用于检查功能和区分具体后端选择。

<!-- book:footer -->
---

← 上一节 [4.5 Transformer Block](block.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.1 BPE 与对话模板](tokenizer.md) →
<!-- /book -->

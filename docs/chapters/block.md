# 4.5　拼出完整的 Transformer Block

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 4 章　构建 Transformer](../../README.md#chapter-4)　·　[代码](#code-block)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#block)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#block/ide)

建议先读　[4.2 多头注意力](heads.md)　·　[4.3 因果与填充掩码](mask.md)　·　[4.4 位置编码与 RoPE](rope.md)　·　[2.5 初始化与归一化](norm.md)

<details>
<summary>本节目录</summary>

- [01　从输入到输出，哪些量不能改变](#contract)
- [02　先归一化还是先相加](#norm)
- [03　用两个坐标判断第二个分支读的是谁](#numbers)
- [04　SwiGLU 用哪一条路径开门](#gate)
- [05　怎样公平比较两种前馈结构](#parameters)
- [06　拼接你已经实现的三个模块](#torch)
- [07　从相同形状里找错误](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

读到“它”时，自注意力先把“小猫”等位置的信息带过来，前馈层再把“它”这一行里的各个特征重新组合。这两个步骤顺次执行。每做完一步，为什么还要把这一步的输入加回来？

<a name="contract"></a>

## 从输入到输出，哪些量不能改变

我们做一个用于下一词预测的解码器块。输入 $`X`$ 和输出 $`Y`$ 都是 $`B\times T\times D`$。$`B`$ 条序列独立计算，$`T`$ 个位置的顺序保持不变，每个位置在块的入口和出口都有 $`D`$ 个坐标。这份约定让第 1 层的输出可以直接喂给第 2 层。

自注意力在允许范围内汇总其他位置的信息。前馈网络（Feed-Forward Network，FFN）把一个位置的向量映射成新的向量，参数在所有位置共享。两者之间的中间结果记为 $`U`$。

| 运算 | 输入 | 输出 | 沿哪一轴交换信息 |
|---|---|---|---|
| RMSNorm | $`B\times T\times D`$ | 同形 | 同一行的特征 |
| 多头注意力 | $`B\times T\times D`$ | 同形 | 先投影特征，再沿键位置聚合 |
| 门控扩张 | $`B\times T\times D`$ | $`B\times T\times F`$ | 同一位置的特征 |
| 压回原宽度 | $`B\times T\times F`$ | $`B\times T\times D`$ | 沿隐藏特征求和 |
| 残差相加 | 两个同形张量 | 同形 | 相同样本、位置和坐标逐一相加 |

这里 $`F`$ 是前馈层的隐藏宽度。它和头数没有直接关系。原始 Transformer 的解码器还会读取编码器输出。本节只处理一条自回归序列，所以使用带因果掩码的自注意力和前馈层。

<a name="norm"></a>

## 先归一化还是先相加

标量版前置归一化 $`u=x+a(n(x))`$ 的导数为 $`1+a'(n(x))n'(x)`$。后置版 $`u=n(x+a(x))`$ 的导数为 $`n'(x+a(x))(1+a'(x))`$，直连项也经过归一化。

写 $`A`$ 表示多头注意力，$`F_{\rm net}`$ 表示前馈网络，$`N_1,N_2`$ 是两套各自带参数的归一化。Pre-Norm 表示在送入一个子层前归一化。

```math
U=X+A(N_1(X)),\qquad
Y=U+F_{\rm net}(N_2(U)).
```

用相同记号写出 Post-Norm。这里先相加，归一化处理相加之后的值。

```math
U=N_1(X+A(X)),\qquad
Y=N_2(U+F_{\rm net}(U)).
```

两种写法都把分支输出和原输入相加，数值却可能不同。最容易验证的情况是把子层输出都设成零。Pre-Norm 的输出正好等于 $`X`$。Post-Norm 的结果变成 $`N_2(N_1(X))`$，通常会改变输入。

先读第一排，输入 $`X`$ 沿绿色路径保留下来，与自注意力的结果相加得到 $`U`$。接着从第二排的 $`U`$ 继续读。它就是第一排的终点，现在要加回的是 $`U`$，不再是最初的 $`X`$。切到 Post-Norm，看看每次相加后还要多走哪一步。

<!-- book:widget:residual -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/block-1.png">
  <img src="../images/figures/block-1.png" width="100%" alt="图 4.5-1　归一化与两条残差路径的先后次序">
</picture>

**图 4.5-1　归一化与两条残差路径的先后次序。** 顺着绿色路径走，输入直接加到注意力输出上，中间结果再加到前馈层输出上。在图示的 Pre-Norm 结构里，两个子层各自先读归一化后的表示。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#block/norm)
<!-- /book -->

再看梯度。为方便讨论，把一个子层里所有坐标按固定顺序拉成一列。$`J_A`$ 表示注意力输出对输入的雅可比矩阵，$`J_N`$ 同理。对于 $`u=x+A(N(x))`$，对每一个输入坐标求偏导，先得到直接路径的单位矩阵，再加上支路的链式法则结果。

```math
J_{\rm pre}=I+J_A(N(x))J_N(x).
```

对 $`u=N(x+A(x))`$，先求里面的导数，再乘外面归一化的导数。

```math
J_{\rm post}=J_N(x+A(x))(I+J_A(x)).
```

若损失对输出的梯度是列向量 $`g`$，反向传播就乘 $`J^\top g`$。第一种结构展开后有一项原封不动的 $`g`$，第二种结构的两条路径都经过归一化。这个区别有助于理解深层优化的差异。支路也可能放大或抵消梯度，存在直接路径不能保证训练总是稳定。

<a name="numbers"></a>

## 用两个坐标判断第二个分支读的是谁

先把每个复杂子层临时换成“乘一个固定数”。选 $`X=[1,1]`$，归一化用不含偏置、增益为 1 的 RMSNorm。为手算方便这里省略正的小量，并且不取零向量。

```math
N(x)=\frac{x}{\sqrt{(x_1^2+x_2^2)/2}}.
```

让第一条分支乘 $`-2`$，第二条乘 $`1`$。第一次归一化后还是 $`[1,1]`$，加完注意力分支得到

```math
U=[1,1]-2[1,1]=[-1,-1].
```

现在 $`N(U)=[-1,-1]`$。正确结果与一种看似合理的错误写法分别是

```math
Y=U+N(U)=[-2,-2],\qquad
Y_{\rm wrong}=U+N(X)=[0,0].
```

如果第一条分支只把 $`X`$ 放大为正数倍，省略稳定项时两次归一化的值正好相同，错误反而测不出来。设计反例时故意让中间量换个方向，测试才能区分两种连接方式。

若第一条分支让残差变成 (3,3)，忽略小常数时均方根为 3，归一后为 (1,1)。下一条分支读归一结果，直连仍保留原来的 (3,3)。

<a name="gate"></a>

## SwiGLU 用哪一条路径开门

一个普通两层 FFN 会把输入乘以扩张矩阵、通过激活函数，再乘第二个矩阵。SwiGLU 加了一条并行投影。对已经归一化的一行 $`z`$，用下面的三个矩阵。

| 数学右乘权重 | 形状 | 代码名字 |
|---|---|---|
| $`W_g`$ | $`D\times F`$ | `gate` |
| $`W_u`$ | $`D\times F`$ | `up` |
| $`W_d`$ | $`F\times D`$ | `down` |

第一条路算控制信号，第二条路提供被控制的特征。$`\odot`$ 表示对应坐标相乘，和需要消掉中间轴的矩阵乘法不同。

```math
g=zW_g,\qquad u=zW_u,
\qquad {\mathrm{SiLU}}(a)=a\sigma(a).
```

```math
F_{\rm net}(z)=({\mathrm{SiLU}}(g)\odot u)W_d.
```

取 $`g=[0,\ln 3]`$、$`u=[5,2]`$、$`W_d=I_2`$。第一项 $`{\mathrm{SiLU}}(0)=0`$，所以尽管对应特征值为 5，这一路没有贡献。第二项 $`\sigma(\ln3)=3/4`$，因此输出为 $`[0,1.5\ln3]\approx[0,1.648]`$。SiLU 可以为负也可以大于 1，“门”在这里描述的是调制作用，不能把门值当作概率。

如果输出端传回的行梯度是 $`\delta`$，先算 $`r=\delta W_d^\top`$，再把乘法沿两条路径拆开。$`\sigma'(g)=\sigma(g)(1-\sigma(g))`$，所以

SwiGLU 把 Swish 即 SiLU 用在门控线性单元中。门和值各用一份升维权重，再用一份降维权重，所以忽略偏置共有 $`DF+DF+FD=3DF`$ 个参数。

```math
\nabla_u\mathcal L=r\odot{\mathrm{SiLU}}(g),
\qquad
\nabla_g\mathcal L=r\odot u\odot{\mathrm{SiLU}}'(g).
```

```math
{\mathrm{SiLU}}'(g)=\sigma(g)+g\sigma(g)(1-\sigma(g)).
```

注意 $`g=0`$ 时，传向 $`u`$ 的梯度为零，而传向 $`g`$ 的局部导数仍有 $`1/2`$。输出当前关上，不代表控制它的参数以后都学不到。

<a name="parameters"></a>

## 怎样公平比较两种前馈结构

普通 FFN 取隐藏宽度 $`4D`$，忽略偏置，两个权重共 $`8D^2`$ 个参数。门控结构多一张矩阵，共有 $`3DF`$ 个。希望保持参数量相近，就要解

```math
3DF=8D^2,\qquad F=\frac{8D}{3}.
```

以 $`D=12`$ 为例，普通隐藏宽度为 48，门控隐藏宽度为 32。两者的前馈参数均为 1152。加上多头注意力的 576 和两层 RMSNorm 的 24 个增益，总数为 1752。实际系统为了计算效率常把隐藏宽度取整，此时要用取整后的数字重新记账。

<a name="torch"></a>

## 拼接你已经实现的三个模块

下面的代码直接调用前面写过的拆头与拼头、旋转和掩码。它假设本批没有填充，所有位置都有效。已有缓存时，传入的 `x` 只含新增词。想单独执行这段代码，需要把它放在练习包里，让以点号开头的导入能找到同目录的文件。

<!-- book:code:block -->
<a name="code-block"></a>

[查看源文件 `block.py`](../../labs/solutions/block.py)

```python
"""4.5 可复用的解码器块。无偏置、无 Dropout、输入不含填充。"""
import torch
from torch import nn
from torch.nn import functional as F
from .heads import split_heads, join_heads
from .mask import allowed, masked_attention
from .rope import rotary


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        """沿最后一轴求均方根。"""
        a = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        z = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.gain.to(x.dtype)


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        if heads < 1 or width % (2 * heads):
            raise ValueError("要求各头等宽，且每头有偶数个坐标")
        self.heads = heads
        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.q, self.k, self.v, self.o = [
            nn.Linear(width, width, bias=False) for _ in range(4)]
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, past=None):
        """x 是 [B,T,D]。返回输出和本层新缓存，已有键已旋转，不能再次旋转。"""
        u = self.n1(x)
        q, k, v = [split_heads(f(u), self.heads) for f in (self.q, self.k, self.v)]
        offset = 0 if past is None else past[0].size(-2)
        q, k = rotary(q, offset), rotary(k, offset)
        if past is not None:
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
        valid = torch.ones(x.size(0), k.size(-2), dtype=torch.bool, device=x.device)
        y, _ = masked_attention(q, k, v, allowed(valid, x.size(1)))
        mid = x + self.o(join_heads(y))
        z = self.n2(mid)
        out = mid + self.down(F.silu(self.gate(z)) * self.up(z))
        return out, (k, v)
```

**预期输出 · 仅定义，不打印**

输入形状为 [1,3,8]，用 2 个头且没有旧缓存。Block 返回 [1,3,8] 的输出和一对缓存，键和值的形状均为 [1,2,3,4]。
<!-- /book -->

逐行追踪第一层。`n1(x)` 只计算供注意力读取的值，后面仍保留原始 `x`。`split_heads` 把每个词的投影切成多头。`rotary` 只用于查询和键。缓存把过去的键和值沿位置轴接回，不能沿特征轴接。最后一次 `join_heads` 把多个头整理成同一词的特征。

取输入 `[1,2,8]`，两头各宽 4。拆头后 `[1,2,2,4]`，合头回 `[1,2,8]`。前馈中间宽度可变，但两次残差相加前都要恢复宽度 8。

前向还返回了 `(k, v)`。训练时若整段已有输入，可以丢弃这个返回值。增量推理时每层各留一份。第 5.4 节会用逐词和整段结果的差值检查缓存。这个版本为了教学每次用 `cat`，会反复分配和复制，不适合用来估计生产系统的速度。

`nn.Parameter` 登记可学习增益。低精度输入先转到 FP32 再平方，减少溢出。`keepdim=True` 留下 `[B,T,1]`，`rsqrt` 求平方根的倒数，乘回每个通道。

<a name="practice"></a>

## 从相同形状里找错误

| 怀疑的问题 | 给程序什么输入 | 应该看到什么 |
|---|---|---|
| 第二条残差仍取旧输入 | 使用前面的翻转例子 | 得到 $`[-2,-2]`$ |
| 多次使用同一套归一化参数 | 只改 `n2.gain` | `n1.gain` 保持不变 |
| 把门和内容交换 | 让一个门值为 0、内容为 5，另一门值取负 | 用非对称输入逐项对照两条投影 |
| 时间和特征的归一化轴混了 | 只改最后一词 | 因果模式下前面输出不应跟着变 |

误沿 `-2` 即时间轴求均方根，改最后一个词会改变前面各位置的分母。固定前缀只换末词，前缀输出应保持不变。

先检查无缓存输出同形，再把两条残差分支的权重置零，输出应等于输入。最后把输入拆成两段，将第一段缓存传给第二段，与整段输出对齐。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 两个子层都输出零。没有最后一层额外归一化时，Pre-Norm 块返回什么？**

- A. 零向量
- B. 原输入
- C. 归一化两次的输入

<details>
<summary>核对答案与理由</summary>

**B**　每一条分支都在原输入上加零，所以两次相加都保持原值。

</details>

**2. 普通 FFN 宽度 4D，门控层希望匹配它的参数量。隐藏宽度大约取多少？**

- A. 8D/3
- B. 4D
- C. 8D

<details>
<summary>核对答案与理由</summary>

**A**　门控层有三张矩阵，3DF 与 8D² 相等时 F 为 8D/3。

</details>

**3. 门的输入为 0，此时 SiLU 的导数是多少？**

- A. 0
- B. 1
- C. 1/2

<details>
<summary>核对答案与理由</summary>

**C**　用乘积法则求导，第一项 sigmoid(0) 为 1/2，另一项含有因子 0。

</details>
<!-- /book -->

网页里先用两个标量分支复现残差。完整练习是 `labs/unit/block.py`。依次完成 `heads.py`、`mask.py`、`rope.py`，再用 `python -m labs.check block` 比较整层输出、输入梯度、参数梯度和带缓存的分段前向。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-block"></a>

#### 两次残差相加

x 是单个词元向量。用 RMSNorm 作为前置归一化，增益为 1，忽略稳定项，零向量归一化为零。用乘标量 a 和 b 模拟两个子层，依次执行归一化、子层、残差加法，返回最终向量。

- x　单个词的特征列表。
- a、b　两个分支各自的乘数，允许为负。

和输入等长的一维列表。

```python
import math

def solve(x, a, b):
    # 先归一化整行，再乘 a，加回原值。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#block/ide/block)

**正同向**

输入　`[[1,-1],2,3]`

输出　`[6,-6]`

先归一化整行，再乘 a，加回原值。

<details>
<summary>逐步提示</summary>

1. 先归一化整行，再乘 a，加回原值。
2. 第二次归一化必须读取更新后的中间值。

</details>

<details>
<summary>查看本题 5 组测试</summary>

**正同向**

```json
{"input":[[1,-1],2,3],"expected":[6,-6]}
```

先归一化整行，再乘 a，加回原值。

**零向量**

```json
{"input":[[0,0],1,1],"expected":[0,0]}
```

第二次归一化必须读取更新后的中间值。

**恒等路径**

```json
{"input":[[3,4],0,0],"expected":[3,4]}
```

第二次归一化必须读取更新后的中间值。

**翻转方向**

```json
{"input":[[1,1],-2,1],"expected":[-2,-2]}
```

第二次归一化必须读取更新后的中间值。

**均方根不是范数**

```json
{"input":[[0,2],1,0],"expected":[0,3.414213562373095]}
```

平方和还需除以特征数，再开平方。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(x, a, b):
    for scale in (a,b):
        rms = math.sqrt(sum(t*t for t in x)/len(x)) or 1
        x = [t+scale*t/rms for t in x]
    return x
```

</details>

**完整手写任务**　补全 [labs/unit/block.py](../../labs/unit/block.py)，从 仓库或练习包根目录运行 `python -m labs.check block`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [原始 Transformer，§3.1 和 §3.3](https://arxiv.org/pdf/1706.03762#page=3) 提供注意力、逐位置前馈层和残差的基本组合。这里用单向解码器教学。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/pdf/2002.04745) 分析了特定初始化及理论假设下归一化位置与梯度的关系。
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) 给出门控前馈形式和匹配参数预算的比较方法。[RMSNorm 原论文](https://arxiv.org/pdf/1910.07467) 解释去掉中心化的归一化形式。

<!-- book:footer -->
---

← 上一节 [4.4 位置编码与 RoPE](rope.md)　·　[全书目录](../../README.md#contents)　·　下一节 [4.6 FlashAttention](flash.md) →
<!-- /book -->

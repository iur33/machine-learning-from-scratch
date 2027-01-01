# 2.1　MLP 与激活函数

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-activations)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#activations)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#activations/ide)

建议先读　[1.1 矩阵、转置与广播](axes.md)

<details>
<summary>本节目录</summary>

- [01　堆很多层，为什么还是一条直线](#linear)
- [02　两个 ReLU 如何算出异或](#xor)
- [03　用导数看一个神经元还能不能学习](#local)
- [04　GELU 与 SiLU 的负半轴](#smooth)
- [05　从单个激活到两路相乘](#swiglu)
- [06　手写时分清两个乘号](#code)
- [07　改掉一个偏置再试试](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

两个开关控制一盏灯。只有一个开关打开时灯亮，两个都开或都关时灯灭。一个线性分类器能学会这四种情况吗？这一节从这个问题出发，看到神经元之间加上非线性后，网络究竟多了哪种能力。

<a name="linear"></a>

## 堆很多层，为什么还是一条直线

把两个开关写成 $`x=(x_1,x_2)^\top`$，每一项是 0 或 1。单个感知机先算 $`s=w_1x_1+w_2x_2+b`$，再按 $`s\gt{}0`$ 判灯亮。四行数据要求它同时满足

一行两维输入乘 `[2,3]` 再乘 `[3,1]`，若中间没有非线性，就能把权重合并成 `[2,1]`，偏置合并成 $`b_1^\top W_2+b_2`$。

```math
b\le0,\qquad
w_1+b\gt{}0,\qquad
w_2+b\gt{}0,\qquad
w_1+w_2+b\le0.
```

两个严格正的不等式相加，要求 $`w_1+w_2+2b\gt{}0`$。另外两个不等式相加却要求同一个量不大于 0。矛盾说明这样的权重不存在。即便把分数交给 Sigmoid 后按 0.5 阈值分类，边界也没有变。

Sigmoid 单调且在零处取 0.5，所以用 0.5 判正与看分数是否大于零等价。仅在末尾加它不会让直线边界弯曲。

多层感知机（MLP）把一层的输出当作下一层的输入。若中间只做两次仿射变换，对单个行样本展开有

```math
(x^\top W_1+b_1^\top)W_2+b_2^\top
=x^\top(W_1W_2)+(b_1^\top W_2+b_2^\top).
```

右边仍可合并成一套权重和偏置。增加深度可以改变参数化方式，若中间很窄还会限制乘积的秩，单靠这个操作无法解决刚才的线性不可分问题。

<a name="xor"></a>

## 两个 ReLU 如何算出异或

ReLU 取 $`R(u)=\max(0,u)`$，正半轴原样通过，负半轴归零。先把两个开关相加得到 $`s=x_1+x_2`$。第一个神经元输出 $`h_1=R(s)`$，第二个输出 $`h_2=R(s-1)`$。最后令 $`\hat y=h_1-2h_2`$。当 $`s`$ 越过 1，第二个神经元才开始抵消第一个神经元的增长。

| $`x_1,x_2`$ | $`s`$ | $`h_1`$ | $`h_2`$ | $`\hat y`$ |
|---|---:|---:|---:|---:|
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 1 | 0 | 1 |
| 1, 0 | 1 | 1 | 0 | 1 |
| 1, 1 | 2 | 2 | 1 | 0 |

把四种输入按行叠起来，$`X`$ 形状为 $`4\times2`$，$`H`$ 为 $`4\times2`$。矩阵表达式如下，$`R`$ 对每个元素分别操作。

这里全 1 列有四行，乘偏置行得到四份副本。逐行看，两个隐藏单元收到的是各自的偏置。

```math
W_1=\begin{bmatrix}1&1\\1&1\end{bmatrix},\qquad
b_1^\top=[0,-1],\qquad
W_2=\begin{bmatrix}1\\-2\end{bmatrix}.
```
```math
H=R(XW_1+\mathbf1 b_1^\top),\qquad
\hat Y=HW_2\in\mathbb R^{4\times1}.
```

若在最后再加一个 ReLU，这四行的数值不会改变。但在输出恰为零的点上，反传结果可能不同。验证一张真值表只说明存在这样一组参数。即使满足通用逼近定理的条件，定理也不保证随机初始化后一定能通过有限次更新找到需要的参数，更不保证在未见输入上表现好。

通用逼近定理讨论在紧集上用足够宽、配合适当非线性的网络逼近连续函数。它不保证给定宽度就够，也不保证训练能找到那组权重。

<a name="local"></a>

## 用导数看一个神经元还能不能学习

上游梯度 $`g=\partial L/\partial h`$ 表示后面的计算对 h 有多敏感。若 $`h=\max(0,u)`$，正区间传回 g，负区间传回 0。

反传到某个神经元时，设它的上游梯度为 $`g=\partial L/\partial h`$，且 $`h=\phi(u)`$，则 $`\partial L/\partial u=g\phi'(u)`$。当 $`u\lt{}0`$，ReLU 的局部导数为 0，任务损失沿这条支路回不到前面的参数。若对所有训练样本都长期如此，这个单元就很难从这条路径恢复。$`u=0`$ 处左右导数不同，代码约定取 0。

Sigmoid 将输入压到 $`(0,1)`$，导数为 $`\sigma(u)(1-\sigma(u))`$，最大只有 $`1/4`$。它很适合表示开关比例或二分类概率。若深层隐变量反复乘小导数，梯度可能衰减。$`\tanh u`$ 允许负输出，导数为 $`1-\tanh^2u`$，大幅值时也会趋向饱和。

$`(1+e^{-u})^{-1}`$ 求导得 $`e^{-u}/(1+e^{-u})^2`$，拆成 $`\sigma(u)[1-\sigma(u)]`$。在零点两因子各为 0.5，斜率为 0.25。

回到开关都关着的那一行。此时 $`s=0`$，第二个神经元收到的输入是 $`s-1=-1`$。ReLU 在这里输出 0，导数也为 0。换一个激活函数，这两个数还会同时归零吗？

<a name="smooth"></a>

## GELU 与 SiLU 的负半轴

记 $`\Phi(u)=P(Z\le u)`$ 为标准正态随机变量 $`Z`$ 的累积分布函数，$`\varphi(u)=e^{-u^2/2}/\sqrt{2\pi}`$ 为它的密度。GELU 用 $`u`$ 自己决定的比例 $`\Phi(u)`$ 缩放输入。这里计算的是一个确定值，前向不抽随机数。

```math
{\mathrm{GELU}}(u)=u\Phi(u),\qquad
{\mathrm{GELU}}'(u)=\Phi(u)+u\varphi(u).
```

求导用乘法法则，第二项来自积分上限的变化。$`u=-1`$ 时，函数值约为 $`-0.1587`$，导数为 $`0.1587-0.2420\approx-0.0833`$。实现时可以用误差函数 $`{\mathrm{erf}}`$，因为 $`\Phi(u)=(1+{\mathrm{erf}}(u/\sqrt2))/2`$。一些库也提供双曲正切近似，严格对数值时需选同一版本。

ReLU 用硬开关，GELU 用标准正态左侧面积 $`\Phi(u)=[1+\mathrm{erf}(u/\sqrt2)]/2`$ 作软开关。面积对右端点的导数是密度 $`\phi(u)`$，故乘积求导得 $`\Phi(u)+u\phi(u)`$。

SiLU 是把输入乘以自身的 Sigmoid，也常称为参数取 1 的 Swish。代入 Sigmoid 的导数便能算出

```math
{\mathrm{SiLU}}(u)=u\sigma(u),\qquad
{\mathrm{SiLU}}'(u)=\sigma(u)+u\sigma(u)(1-\sigma(u)).
```

在 $`-1`$ 处，函数值约为 $`-0.2689`$，导数约为 $`0.0723`$。若上游梯度是 2，ReLU、GELU、SiLU 对输入的梯度依次为 0、约 $`-0.1666`$、约 $`0.1447`$。更平滑的函数也可能在某些区间斜率很小，不能据此保证深网一定好训练。

在 $`u=-2`$，GELU 的导数约 $`0.023-2(0.054)=-0.085`$。SiLU 的导数 $`\sigma(u)[1+u(1-\sigma(u))]`$ 在这里也为负。两者在零点斜率又变正，因此负半轴各有一个小谷。

把刚才的 $`-1`$ 放在横轴上。先沿竖线找三条曲线的高度，再切换到“局部导数”。第二种读法问的是，输入从这里稍微增加时，输出是上升还是下降。

<!-- book:widget:activations -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/activations-1.png">
  <img src="../images/figures/activations-1.png" width="100%" alt="图 2.1-1　同一负输入下的三种激活函数">
</picture>

**图 2.1-1　同一负输入下的三种激活函数。** 当输入为 −1 时，ReLU 输出 0，GELU 和 SiLU 分别约为 −0.159 和 −0.269。比较曲线斜率，还能看出三者会把多少梯度传回输入。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#activations/smooth)
<!-- /book -->

例如在 $`-1`$ 附近把输入增加 0.01，GELU 的输出大约会再减小 $`0.0833\times0.01`$。它在这一小段向下走。换回开关例子时，如果直接把 ReLU 换掉，原来四个精确的输出也要重新核算。

<a name="swiglu"></a>

## 从单个激活到两路相乘

Transformer 的前馈层通常在同一词元的特征之间计算。先把输入的所有前导轴暂时合成 $`N`$ 行，特征宽度记为 $`D`$，中间宽度为 $`F`$。SwiGLU 从同一行输入得到一份门信号和一份内容，最后按坐标相乘。

文本张量 `[B,T,D]` 的每个位置共用投影，只有最后一维从 D 变 F。两条支路都得到 `[B,T,F]`，同一位置同一通道相乘。

| 项 | 乘法 | 形状 |
|---|---|---|
| 门分数 | $`G=XW_g`$ | $`(N,D)(D,F)\to(N,F)`$ |
| 内容 | $`U=XW_u`$ | $`(N,D)(D,F)\to(N,F)`$ |
| 门控结果 | $`M={\mathrm{SiLU}}(G)\odot U`$ | $`N\times F`$ |
| 压回原宽度 | $`Y=MW_d`$ | $`(N,F)(F,D)\to(N,D)`$ |

$`\odot`$ 表示相同坐标相乘，没有消掉某一条轴。若 $`G=(0,1,-1)`$、$`U=(4,2,-2)`$，得到 $`M\approx(0,1.4621,0.5379)`$。第三项中负数乘负数变成正数。SiLU 的输出也能大于 1，所以不能把这个门解释为概率。考虑一个坐标 $`m={\mathrm{SiLU}}(g)u`$，反传会分成两条路。

门值约 $`(0,0.7311,-0.2689)`$，乘 $`(4,2,-2)`$ 得 $`(0,1.4622,0.5378)`$。忽略偏置，普通升降维共 $`2D(4D)`$ 个权重，三份投影共 $`3DF`$，相等时 $`F=8D/3`$。

```math
\frac{\partial L}{\partial g}=\frac{\partial L}{\partial m}u\,{\mathrm{SiLU}}'(g),\qquad
\frac{\partial L}{\partial u}=\frac{\partial L}{\partial m}{\mathrm{SiLU}}(g).
```

忽略偏置，普通中间宽度为 $`4D`$ 的两层前馈网络有 $`8D^2`$ 个参数。SwiGLU 有三块矩阵共 $`3DF`$ 个参数。若想保持近似相同参数量，可以令 $`F\approx8D/3`$，再根据实现需要取整。比较两种激活的效果时，若固定相同中间宽度，参数量已经一起变化。

<a name="code"></a>

## 手写时分清两个乘号

<!-- book:code:activations -->
<a name="code-activations"></a>

[查看源文件 `activations.py`](../../labs/solutions/activations.py)

```python
"""2.1 用分段线性单元表达异或，并拆开平滑门控。"""
import math
import torch


def xor(x):
    """输入 [...,2] 的浮点 0/1 值，仅用线性组合和 ReLU 返回 [...] 的异或结果。"""
    s = x.sum(-1)
    return s.relu() - 2 * (s - 1).relu()


def gelu(x):
    """用 erf 实现精确的逐元素 GELU，不用 tanh 拟合。"""
    return x * (1 + torch.erf(x / math.sqrt(2))) / 2


def swiglu(x, gate, up, down):
    """x[...,D]，gate 与 up 是 [D,F]，down 为 [F,D]。无偏置，返回 [...,D]。"""
    g = x @ gate
    v = x @ up
    return (g * g.sigmoid() * v) @ down
```

**预期输出 · 仅定义，不打印**

把 [0,0]、[0,1]、[1,0]、[1,1] 作为四行输入，xor 返回 [0,1,1,0]。只有两个数不同的行得到 1。
<!-- /book -->

`x @ gate` 的输出是每个位置对一组可学习方向的投影，`g * g.sigmoid() * v` 才是逐坐标运算。两份分支交换后形状完全一样，数值会变。核对时要用不同的 `gate` 和 `up`，并比较两份权重各自的梯度。

省略号代表保留的前导轴。把 `[2,5,D]` 临时摊成 `[10,D]`，投影后再还原成 `[2,5,F]`，就能逐个位置核对。

<a name="practice"></a>

## 改掉一个偏置再试试

把异或网络第二个偏置从 $`-1`$ 改成 $`-0.5`$。输入 $`(0,1)`$ 时，第二个神经元输出 0.5，最终输出变成 0。试着画出 $`s`$ 从 0 到 2 时两种网络的折线，指出斜率在哪变号。

负数 a 用 $`e^a/(1+e^a)`$，非负数用 $`1/(1+e^{-a})`$。两支的指数都不大于零，可用正负 1000 检查溢出。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 仿射层连用两次，中间没有激活，能否表达异或分类边界？**

- A. 能，因为有两套权重
- B. 不能，两层可以合成一次仿射变换
- C. 只要没有偏置就能

<details>
<summary>核对答案与理由</summary>

**B**　合并之后仍是一条直线，四个角的线性不等式互相矛盾。

</details>

**2. SiLU(−1) 约为 −0.269，内容是 −2，门控结果是多少？**

- A. 约 0.538
- B. 约 −0.538
- C. 0

<details>
<summary>核对答案与理由</summary>

**A**　SiLU 的值可以是负的，负值乘负值为正。

</details>

**3. 普通两层前馈宽 4D，换成三矩阵门控并匹配参数量，中间宽度约多少？**

- A. 4D
- B. 2D
- C. 8D/3

<details>
<summary>核对答案与理由</summary>

**C**　忽略偏置，令 3DF 与 8D² 相等。

</details>
<!-- /book -->

先在网页实现门控乘法，再在 `labs/unit/activations.py` 里写异或、GELU 和完整 SwiGLU。运行 `python -m labs.check activations`。下一节将两条分支接回同一输入，看它为什么需要收到两份梯度。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-activations"></a>

#### 拆开 SwiGLU

给定两个已经过线性投影的等长向量 g 和 v，逐项计算 SiLU(g) 乘 v。暂不做下投影。正负大分数也要稳定。

- g · 门分支分数
- v · 内容分支，不做激活

与输入等长的实数列表。

```python
import math

def solve(g, v):
    # 把 SiLU(x) 拆成 x 乘 sigmoid(x)。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#activations/ide/activations)

**门与内容分工**

输入　`[[0,1,-1],[4,2,-2]]`

输出　`[0,1.462117157,0.537882843]`

两个向量的角色不能对调。

<details>
<summary>逐步提示</summary>

1. 把 SiLU(x) 拆成 x 乘 sigmoid(x)。
2. 负分数用 exp(x)/(1+exp(x)) 计算 sigmoid，避免 exp(1000)。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**门与内容分工**

```json
{"input":[[0,1,-1],[4,2,-2]],"expected":[0,1.462117157,0.537882843]}
```

两个向量的角色不能对调。

**方向保留**

```json
{"input":[[1,-1],[-1,1]],"expected":[-0.731058579,-0.268941421]}
```

SiLU 的负半轴不会全部归零。

**别丢掉因子**

```json
{"input":[[2],[3]],"expected":[5.284782468]}
```

乘门值之前还有一次 x。

**极端值**

```json
{"input":[[-1000,1000],[2,-1]],"expected":[0,-1000]}
```

负数改用 exp(x) 一侧。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(g, v):
    out = []
    for a, b in zip(g, v):
        p = 1/(1+math.exp(-a)) if a >= 0 else math.exp(a)/(1+math.exp(a))
        out.append(a*p*b)
    return out
```

</details>

**完整手写任务**　补全 [labs/unit/activations.py](../../labs/unit/activations.py)，从 仓库或练习包根目录运行 `python -m labs.check activations`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》多层感知机](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html) 用于连续仿射层合并与激活函数的动机。
- [GELU 原论文](https://arxiv.org/pdf/1606.08415) 和 [Searching for Activation Functions](https://arxiv.org/pdf/1710.05941) 分别给出高斯门和 Swish 的形式。这里对比同一负输入的局部导数。
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) 提供门控前馈层与相近参数预算的比较方式。[第 4.5 节](block.md) 会把它接到残差分支上。

<!-- book:footer -->
---

← 上一节 [1.6 从决策树到 GBDT](trees.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.2 反向传播与计算图](bp.md) →
<!-- /book -->

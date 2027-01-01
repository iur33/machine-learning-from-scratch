# 1.3　Softmax 与多分类交叉熵

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 1 章　数学与机器学习](../../README.md#chapter-1)　·　[代码](#code-softmax)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#softmax)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#softmax/ide)

建议先读　[1.2 概率、似然与 MAP](prob.md)　·　[1.1 矩阵、转置与广播](axes.md)

<details>
<summary>本节目录</summary>

- [01　分数为什么要先取指数](#scores)
- [02　三个分数只算一次](#one)
- [03　第一条推导，从对数分母直接求导](#short)
- [04　第二条推导，把每条路径写清楚](#jacobian)
- [05　从一个样本回到每个参数](#parameters)
- [06　什么时候不能照抄预测减真实](#limits)
- [07　让大分数也能计算](#code)
- [08　先推一遍，再用三个办法验算](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

一张图只能属于猫、狗、车三类中的一类。模型给了三个分数，最大的那个是猫，真实标签却是狗。我们要知道它错得多严重，还要知道三个分数分别该怎么动。先只盯住狗这一类，算清楚它分到多少概率。

<a name="scores"></a>

## 分数为什么要先取指数

一个样本用 $`D`$ 个特征描述，分类器为 $`C`$ 个类别产生 $`C`$ 个实数。这些还没归一化的分数叫 logits。能直接把分数除以它们的和吗？比如 $`(-2,1,1)`$ 的和为 0，而 $`(-2,1,2)`$ 除完仍有负数。

先试一组可以口算的分数。按猫、狗、车的顺序，模型给出 $`(\log 2,0,0)`$。这里 $`\log`$ 是自然对数。分别取指数，$`e^{\log 2}=2`$，$`e^0=1`$，三类就分到了 2 份、1 份、1 份。合起来有 4 份，狗占其中 1 份，所以概率是 $`1/4`$。

这个做法叫 Softmax。指数能把有限实数变成正数，又保留原来的排序。把每一项除以总份数，它们相加就等于 1。把刚才的三个数推广到 $`C`$ 类。第 $`i`$ 类的原始分数记为 $`z_i`$，它分到的概率记为 $`p_i`$。

```math
p_i=P_\theta(Y=i\mid x)=\frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}},\qquad
\frac{p_i}{p_j}=e^{z_i-z_j}.
```

这里 $`Y`$ 是随机类别，$`\theta`$ 表示模型参数。若猫的分数比狗高 $`\log 2`$，它们的概率比就是 2。加一个新的候选类别会同时挤压原来各类的概率，二者的比值在原分数不动时仍是 2。这是这种建模选择带来的性质。多标签任务里，一张图可以同时有猫和狗，每个标签可单独设伯努利概率，不能强制它们加起来等于 1。

| 量 | 形状 | 每一行表示什么 |
|---|---|---|
| $`X`$ | $`N\times D`$ | 一个样本的特征 |
| $`W`$ | $`D\times C`$ | 一个输入特征对各类别的权重 |
| $`Z=XW+\mathbf1 b^\top`$ | $`N\times C`$ | 一个样本的所有类别分数 |
| $`P,Y_{\rm onehot}`$ | $`N\times C`$ | 预测分布与独热目标 |
| 整数标签 $`t`$ | $`N`$ | 每个样本的正确类别编号 |

这里把 $`N`$ 张图按行排在一起。手算说的第一类、第二类，对应代码中的编号 0、1。对每一行独立做 Softmax。若沿样本轴做，你把另一张图也放进了当前图片的分母。

$`\mathbf1_N`$ 有 N 行一列，$`b^\top`$ 有一行 C 列。相乘得到 N 份相同的偏置行，正好对应 `+ b`。形状中的 C 表示类别数。

<a name="one"></a>

## 三个分数只算一次

回到同一张图。真实标签是狗，所以在狗对应的位置写 1，其他位置写 0，得到独热向量 $`y=(0,1,0)`$。下面把模型的预测和正确目标并排写。

| 类别与编号 | 指数权重 | 预测概率 $`p`$ | 目标 $`y`$ |
|---|---:|---:|---:|
| 猫 · 0 | 2 | $`2/4=0.5`$ | 0 |
| 狗 · 1 | 1 | $`1/4=0.25`$ | 1 |
| 车 · 2 | 1 | $`1/4=0.25`$ | 0 |

把三个概率分别按目标的 0 或 1 次方相乘，猫和车的因子都是 1，只留下狗的概率。下面用 $`t`$ 表示正确类别。

```math
P_\theta(Y=t\mid x)=\prod_i p_i^{y_i}=p_t,
```
```math
L=-\log p_t=-\sum_i y_i\log p_i
=-\log(1/4)=\log4\approx1.3863.
```

这是观测标签在模型下的负对数似然，也是目标分布与模型之间的交叉熵。给正确答案的概率越小，损失越大。从 $`1/4`$ 提到 $`1/2`$，损失少 $`\log2`$。从 $`1/2`$ 提到 1 也少 $`\log2`$。对数对相同的概率倍数变化给出相同的差值。若各样本标签在给定输入和参数后独立，联合似然相乘，负对数相加，实作中常对有效样本再取平均。

<a name="short"></a>

## 第一条推导，从对数分母直接求导

令 $`S=\sum_i e^{z_i}`$，注意 $`S`$ 依赖所有分数。对一个样本，允许 $`y`$ 是任意固定的归一化目标。先展开每一项。

```math
\log p_i=z_i-\log S,
```
```math
L=-\sum_i y_i z_i+\left(\sum_i y_i\right)\log S
=-\sum_i y_i z_i+\log S.
```

对 $`z_k`$ 求偏导，第一项仅保留下标 $`k`$。第二项先对对数求导，再对 $`S`$ 求导。分母里只有 $`e^{z_k}`$ 依赖这个分数。

```math
\frac{\partial L}{\partial z_k}=-y_k+\frac{1}{S}\frac{\partial S}{\partial z_k}
=-y_k+\frac{e^{z_k}}S.
```
```math
\boxed{\nabla_z L=p-y=(0.5,-0.75,0.25)}
```

假如直接对三个分数做步长 0.1 的梯度下降，它们的改变量为 $`(-0.05,+0.075,-0.025)`$。第二类向上走，第一类向下走得比第三类多。真实神经网络更新的是共享权重，一个样本还会受其他样本影响。三个梯度之和为 0，正好对应把全部分数加同一个数时概率不变。

设 $`S=\sum_i e^{z_i}`$，则 $`L=-\sum_i y_i(z_i-\ln S)=-\sum_i y_i z_i+\ln S`$，最后一步用到标签之和为 1。所有分数同时加 c 不改变损失，所以沿全 1 方向的导数，即各分量梯度之和，为零。

在图中先保持交互图默认温度为 1，也就是不做额外缩放、标签平滑为 0，两个调节量稍后再讲。真实类别是狗，代码编号为 1。顺着这一行读，模型给了 0.25，目标为 1，两者相减得到 $`-0.75`$。

<!-- book:widget:softmax -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/softmax-1.png">
  <img src="../images/figures/softmax-1.png" width="100%" alt="图 1.3-1　三分类的概率、目标和梯度">
</picture>

**图 1.3-1　三分类的概率、目标和梯度。** 猫、狗、车的编号依次为 0、1、2。狗是正确答案，损失为 −log(0.25) ≈ 1.386。它的分数梯度是 −0.75，直接对分数做梯度下降会提高狗的分数。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#softmax/short)
<!-- /book -->

只提高狗的分数，猫和车的分数都不动。为什么它们的概率也跟着变小？三类共用同一个分母，狗的指数权重变大，另外两项就只能分到更小的比例。把图复位后再继续。

<a name="jacobian"></a>

## 第二条推导，把每条路径写清楚

你可能会问，正确类别以外的 $`y_i`$ 全为 0，它们的分数怎么还会收到梯度？先计算概率对分数的导数。令 $`\delta_{ik}`$ 在 $`i=k`$ 时为 1，其他情况为 0。对分子和分母用商法则。

商法则 $`(u/v)'=(u'v-uv')/v^2`$ 中，分母 S 对 $`z_k`$ 的导数总是 $`e^{z_k}`$。同类时分子也求导，得 $`(e^{z_k}S-e^{2z_k})/S^2`$。异类时分子不变，只剩 $`-e^{z_i}e^{z_k}/S^2`$。

```math
\frac{\partial p_i}{\partial z_k}
=\frac{\delta_{ik}e^{z_i}S-e^{z_i}e^{z_k}}{S^2}
=p_i(\delta_{ik}-p_k).
```

同类分量导数是 $`p_i(1-p_i)`$，异类分量是 $`-p_i p_k`$。把所有结果排成雅可比矩阵 $`J`$，第 $`i`$ 行描述第 $`i`$ 个输出随各输入的变化率。

```math
J={\mathrm{diag}}(p)-pp^\top
=\frac1{16}\begin{bmatrix}
4&-2&-2\\-2&3&-1\\-2&-1&3
\end{bmatrix}.
```

损失对概率的导数为 $`-y_i/p_i`$。由于概率为正，可以和上式中的 $`p_i`$ 约掉。现在把所有从 $`z_k`$ 到损失的路径相加。

```math
\frac{\partial L}{\partial z_k}
=\sum_i\frac{-y_i}{p_i}p_i(\delta_{ik}-p_k)
=-y_k+p_k\sum_i y_i.
```

例子里 $`\nabla_p L=(0,-4,0)^\top`$，用 $`J^\top`$ 左乘它 等于把雅可比第二行乘以 $`-4`$ 再写成列。结果仍为 $`(0.5,-0.75,0.25)^\top`$。错误类别通过**共同的分母**影响真实类别。大词表有数万个输出，实际实现会利用这个化简，避免构造完整的 $`C\times C`$ 矩阵。

按列写 $`p=(1/2,1/4,1/4)^\top`$。$`pp^\top`$ 用每个数乘整个横排，所以 $`J_{00}=1/2-1/4=4/16`$，$`J_{01}=0-1/8=-2/16`$。输出占行，输入占列，故 $`\nabla_z L=J^\top(0,-4,0)^\top=(-4/16)(-2,3,-1)^\top`$。此处 J 恰好对称，一般函数没有这个保证。

```math
\nabla_z L=\frac1{16}\begin{bmatrix}4&-2&-2\\[0pt]
-2&3&-1\\[0pt]
-2&-1&3\end{bmatrix}\begin{bmatrix}0\\[0pt]
-4\\[0pt]
0\end{bmatrix}=\frac1{16}\begin{bmatrix}8\\[0pt]
-12\\[0pt]
4\end{bmatrix}=\begin{bmatrix}0.5\\[0pt]
-0.75\\[0pt]
0.25\end{bmatrix}.
```

$`-\sum_i y_i\delta_{ik}+p_k\sum_i y_i`$ 中，第一项只保留 $`i=k`$，第二项的 $`p_k`$ 与 i 无关。标签若归一化，结果就是 $`p_k-y_k`$。

<a name="parameters"></a>

## 从一个样本回到每个参数

把所有 $`p-y`$ 按行叠起来。若训练目标是 $`N`$ 个样本的平均损失，记 $`G=(P-Y_{\rm onehot})/N`$。由 [矩阵求导](axes.md#derivative) 得到

权重梯度用 `[D,N] @ [N,C]` 得 `[D,C]`，输入梯度用 `[N,C] @ [C,D]` 得 `[N,D]`，偏置梯度 `G.sum(0)` 把每列 N 个数相加，剩 `[C]`。

```math
\nabla_W L=X^\top G,\qquad
\nabla_b L=G^\top\mathbf1_N,\qquad
\nabla_X L=GW^\top.
```

一个样本取 $`x=(2,-1)^\top`$，此时 $`X`$ 为 $`1\times2`$，$`G`$ 为 $`1\times3`$，$`X^\top G`$ 把这两个输入特征分别乘上同一行类别梯度。

```math
\nabla_W L=\begin{bmatrix}
1&-1.5&0.5\\[0pt]
-0.5&0.75&-0.25
\end{bmatrix}.
```

第二个特征为负，所以第二行权重梯度的符号反过来。把 $`p-y`$ 直接当成权重梯度会漏掉这一步。

<a name="limits"></a>

## 什么时候不能照抄预测减真实

- 温度 $`T\gt{}0`$ 把输入改成 $`z/T`$。重新计算 $`p`$ 后，对原始 $`z`$ 还要乘 $`1/T`$。图中调整温度，既能改变分布，也能改变导数的尺度。
- 标签平滑用 $`y'=(1-\epsilon)y+\epsilon\mathbf1/C`$。取 $`\epsilon=0.3`$，目标变成 $`(0.1,0.8,0.1)`$。它仍然归一，所以在 $`T=1`$ 时梯度为 $`p-y'`$。
- 类别加权时令 $`a_i=w_i y_i`$。未归约的损失为 $`-\sum_i a_i\log p_i`$，梯度变为 $`p\sum_i a_i-a`$。整数标签的加权批平均还要检查框架用的是样本数还是有效目标的权重之和。
- 换成 $`\tfrac12\|p-y\|^2`$，对 $`p`$ 求导仍给 $`p-y`$，对 $`z`$ 求导却要乘 $`J^\top`$。同一个字母写“输出激活”容易把求导对象混掉。

> 一条可以直接核对的条件是：单样本、单位温度、目标分布归一且固定、无额外加权、Softmax 接交叉熵。此时对原始分数的梯度才直接写作 $`p-y`$。

温度缩放的内层导数是 $`1/T`$。若真类为狗且权重为 3，单样本未求平均的梯度是 $`3(p-y)`$。若改用半平方和，概率梯度 $`p-y`$ 还要左乘 $`J^\top`$，没有交叉熵里的除法来约掉概率。

<a name="code"></a>

## 让大分数也能计算

$`z=(1000,0,-1000)`$ 时，直接算 $`e^{1000}`$ 会溢出。减去每行最大值 $`m`$，分子分母都除以 $`e^m`$，概率不变。真实标签若是最后一类，先算概率再取对数仍可能得到 $`\log0`$。应直接算对数概率。

分数 $`(1000,0,-1000)`$ 减去最大值后为 $`(0,-1000,-2000)`$。浮点数算 $`e^{-2000}`$ 可能得到零，再取对数就成负无穷。直接用分数减对数归一项，第三项约为 $`-2000`$。

```math
\log p_i=(z_i-m)-\log\sum_j e^{z_j-m}.
```

右边的指数至多为 1，和至少为 1。最后一类的对数概率约为 $`-2000`$，它仍是一个可表示的数。

<!-- book:code:softmax -->
<a name="code-softmax"></a>

[查看源文件 `softmax.py`](../../labs/solutions/softmax.py)

```python
"""1.3 学习手写稳定计算，不调用 torch.softmax 或交叉熵封装。"""
import torch


def log_prob(z, temperature=1.):
    """z[N,C] 为有限分数，温度为正。返回逐行 log Softmax。"""
    if temperature <= 0:
        raise ValueError("温度应大于 0")
    shifted = (z-z.max(-1,keepdim=True).values)/temperature
    return shifted-shifted.exp().sum(-1,keepdim=True).log()


def ce(z, y, temperature=1.):
    """真实标签 y[N,C] 是逐行归一的分布。返回批平均交叉熵和对原分数的解析梯度。"""
    if y.shape!=z.shape or (y<0).any() or not torch.allclose(y.sum(1),torch.ones_like(y[:,0])):
        raise ValueError("要求逐行归一的目标分布")
    lp=log_prob(z,temperature)
    loss=-(y*lp).sum(1).mean()
    return loss,(lp.exp()-y)/(len(y)*temperature)


def jacobian(p):
    """单个归一概率向量 [C]，返回温度 1 时概率对分数的雅可比矩阵 [C,C]。"""
    return torch.diag(p)-p[:,None]*p[None,:]
```

**预期输出 · 仅定义，不打印**

给一个样本传入分数 [[0.,0.]] 和目标 [[1.,0.]]。默认温度下，ce 返回约 0.693 的损失和梯度 [[−0.5,0.5]]。
<!-- /book -->

`max(..., keepdim=True)` 留下 $`[N,1]`$ 便于按行相减。`sum(1).mean()` 先把类别贡献相加，再对样本平均。直接对 $`N\times C`$ 个元素取平均会额外除以 $`C`$。训练时把 logits 直接交给 `F.cross_entropy`，它在内部完成对数归一化。对它传一次 Softmax 的结果会再次归一化。

`max(dim=...)` 同时返回最大值和位置，取 `.values` 只留值。`p[:,None]` 是一列，`p[None,:]` 是一行，两者逐元素乘时广播成方阵。对二维批次按行归一时用 `dim=-1`。

给叶子张量 z 设 `requires_grad=True`，再执行 `loss.backward()`，可读 `z.grad`。类别编号模式下，`F.cross_entropy` 接收 `[N,C]` 原始分数和 `[N]` 长整数标签，不要预先做 Softmax。

<!-- run-torch -->
[在互动版查看代码](https://iur33.github.io/machine-learning-from-scratch/#softmax/code/tensor) · [在 Colab 运行原例](https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/softmax.ipynb#scrollTo=softmax-code)

```python
import math
import torch
import torch.nn.functional as F

z = torch.tensor([[math.log(2), 0., 0.]], dtype=torch.float64,
                 requires_grad=True)
loss = F.cross_entropy(z, torch.tensor([1]))
loss.backward()
print(loss.item(), z.grad)     # 1.38629，[[0.5, -0.75, 0.25]]
```

<!-- book:result -->
**预期输出**

```text
1.3862943611198906 tensor([[ 0.5000, -0.7500,  0.2500]], dtype=torch.float64)
```

第一个数是损失。后面三个数是损失对猫、狗、车三个分数的梯度。
<!-- /book -->

<a name="practice"></a>

## 先推一遍，再用三个办法验算

合上上面的推导，把真实类别换成第一类。写出概率、损失和三个梯度。再用 $`L(z+he_k)`$ 与 $`L(z-he_k)`$ 的差除以 $`2h`$，检查第一个分量。取双精度和 $`h=10^{-5}`$，它应接近 $`-0.5`$。

$`e_0=(1,0,0)`$ 表示只动第一项。对称地加减 h 再相减，偶次项抵消。两个接近的数相减容易损失有效数字，建议先用 `float64`，并试几个不同的 h。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 前两个分数同时加 7，第三个不变。什么一定不变？**

- A. 第一类的概率
- B. 前两类概率之比
- C. 第三类的梯度

<details>
<summary>核对答案与理由</summary>

**B**　前两项的分数差不变，其指数之比不变。第三类没有一起平移，整个分布仍会变。

</details>

**2. 预测为 [0.5,0.25,0.25]，真实为第二类。第一类的分数梯度为什么不为 0？**

- A. 三类共享分母
- B. 真实标签写错了
- C. 权重矩阵必须是方阵

<details>
<summary>核对答案与理由</summary>

**A**　第一类分数上升会压低第二类概率。单样本单位温度下，该分量为 0.5。

</details>

**3. 温度为 2，4 个等权样本取均值。对一个样本原始分数求导要乘什么？**

- A. 1/2
- B. 1/4
- C. 1/8

<details>
<summary>核对答案与理由</summary>

**C**　先用缩放后的分数求 p，再对内部的除以 2 求导，同时保留批平均的 1/4。

</details>
<!-- /book -->

网页练习只给一个样本和整数标签。继续完成 `labs/unit/softmax.py`，执行 `python -m labs.check softmax`。测试会比较解析式、自动求导和中心差分，还会换上软标签和不同温度。下一节解释为什么软标签的交叉熵在预测完全一致时仍可能大于零。

这里还可以运行 `python -m labs.gradients softmax`，用[中心差分](../guide/setup.md#gradients)检查三个坐标。把表中三行相加，为什么和应当为零？

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-softmax"></a>

#### 单样本交叉熵

给定一维分数 z 和从 0 开始的真实类别编号 t，返回该样本的交叉熵。用自然对数。大分数也要能算，先减最大值再取指数。

- z · 一个样本的未归一化类别分数
- t · 从零开始的真实类别下标

单个有限的交叉熵数值。

```python
import math

def solve(z, t):
    # 令 m 为最大分数，计算各项 exp(z−m) 的和。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#softmax/ide/softmax)

**均匀三类**

输入　`[[0,0,0],2]`

输出　`1.098612289`

令 m 为最大分数，计算各项 exp(z−m) 的和。

<details>
<summary>逐步提示</summary>

1. 令 m 为最大分数，计算各项 exp(z−m) 的和。
2. 取和的对数再减去偏移后的真实类别分数。

</details>

<details>
<summary>查看本题 5 组测试</summary>

**均匀三类**

```json
{"input":[[0,0,0],2],"expected":1.098612289}
```

令 m 为最大分数，计算各项 exp(z−m) 的和。

**正确类概率很小**

```json
{"input":[[1000,0,-1],1],"expected":1000}
```

取和的对数再减去偏移后的真实类别分数。

**普通三类**

```json
{"input":[[0,1,2],2],"expected":0.4076059644}
```

取和的对数再减去偏移后的真实类别分数。

**全部为负**

```json
{"input":[[-999,-1000],0],"expected":0.3132616875}
```

取和的对数再减去偏移后的真实类别分数。

**分数整体平移**

```json
{"input":[[5.693147180559945,5,5],1],"expected":1.3862943611198906}
```

共同的 5 会抵消。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(z, t):
    m = max(z)
    return math.log(sum(math.exp(x-m) for x in z)) - (z[t]-m)
```

</details>

**完整手写任务**　补全 [labs/unit/softmax.py](../../labs/unit/softmax.py)，从 仓库或练习包根目录运行 `python -m labs.check softmax`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》Softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html) 从类别似然推到交叉熵和梯度。本节增加同一组数字的雅可比核对。
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用来区分类别编号、概率目标、归约和类别权重。遇到三维张量时尤其要看类别轴。
- [Stanford CS229 讲义](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) 从指数族角度解释多分类逻辑回归，可用来进一步理解为什么用分数差描述概率比。

<!-- book:footer -->
---

← 上一节 [1.2 概率、似然与 MAP](prob.md)　·　[全书目录](../../README.md#contents)　·　下一节 [1.4 熵、KL 与知识蒸馏](kl.md) →
<!-- /book -->

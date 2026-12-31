# 1.2　从一次观测推回模型参数

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 1 章　数学与机器学习](../../README.md#chapter-1)　·　[代码](#code-prob)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#prob)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#prob/ide)

建议先读　[1.1 矩阵、转置与广播](axes.md)

<details>
<summary>本节目录</summary>

- [01　先分清在问哪一种问题](#meaning)
- [02　从三次抛掷推到二元交叉熵](#mle)
- [03　先验为什么会移动峰值](#prior)
- [04　平方误差与权重惩罚怎么来的](#gaussian)
- [05　让不同参数一起接受检验](#code)
- [06　用四次观测区分三个估计量](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

同一枚硬币抛了三次，依次是正、正、反。有人说正面概率应当估成三分之二，有人却给出 0.6。两人看到的记录完全一样，为什么结论会不同？

<a name="meaning"></a>

## 先分清在问哪一种问题

把“正面概率是 0.6”当成一个待检验的猜测。若各次抛掷相互独立，恰好按“正、正、反”这个顺序出现的概率是 $`0.6\times0.6\times0.4=0.144`$。如果改猜 0.5，同一串结果的概率是 $`0.5^3=0.125`$。前一个猜测让这份记录更容易出现。

先想清楚刚才固定了什么。给定一枚硬币，问下一次正面有多大可能，是从参数看结果。现在手上已经有三次结果，我们试着换不同的正面概率，看哪个值最能解释这串记录。这种比较叫**似然**。

**概率**是给定模型后，一个事件发生的可能性。若 $`Y\in\{0,1\}`$ 表示是否正面，给定正面概率 $`p=0.6`$，则 $`P(Y=1\mid p)=0.6`$。如果先知道硬币来自哪台机器 $`M`$，条件概率就是在满足条件的样本里重新计算比例。100 枚硬币里有 40 枚来自 A，其中 30 枚第一次抛出正面，那么

```math
P(Y=1\mid M=A)=\frac{P(Y=1,M=A)}{P(M=A)}
=\frac{30/100}{40/100}=0.75.
```

反过来问“已知正面，来自 A 的概率”时，分母应该是所有正面的比例。假如共有 50 枚正面，答案为 $`30/50=0.6`$。条件交换会改变分母。贝叶斯公式利用同一份联合概率的两种写法，把这两种问题接起来。

**密度**用来描述连续观测集中在哪里。称重结果 $`Y`$ 服从连续分布时，恰好等于 3 的概率为零，落入区间的概率才是曲线下的面积。设读数的均值为 $`\mu`$，标准差 $`\sigma=1`$，并假设服从正态分布。模型 A 预测均值为 3，模型 B 预测均值为 7。观察到 $`y=3`$ 时，

```math
f(3\mid\mu)=\frac{1}{\sqrt{2\pi}}e^{-(3-\mu)^2/2},
```
```math
f(3\mid3)\approx0.39894,\qquad
f(3\mid7)\approx0.000134.
```

前者在观测点的密度是后者的 $`e^8`$ 倍。对于很窄的同宽区间，面积之比接近这个数。密度有单位，曲线可以高于 1。比如 $`\sigma=0.1`$ 时峰值约为 3.99，积分仍是 1。

固定读数 3，改变预测均值，就和固定三次抛掷结果、改变正面概率一样，做的是似然比较。上面的函数现在写成 $`\mathcal L(\mu;3)=f(3\mid\mu)`$。给定参数看数据，用概率或密度。给定数据变动参数，比较似然。仅凭刚才那两个数，不能推出“模型 A 正确的概率为 99.97%”。你还没说有哪些候选模型，以及在看数据前有多相信它们。

<a name="mle"></a>

## 从三次抛掷推到二元交叉熵

回到硬币。正面记 1，反面记 0。表示单次结果的随机变量 $`Y_i`$ 服从伯努利分布，$`y_i`$ 是我们实际看到的 0 或 1。把两种情况写在一行里，$`y_i=1`$ 时第二项的指数为零，$`y_i=0`$ 时第一项的指数为零。若各次抛掷在给定同一个 $`p`$ 后相互独立，整段**有顺序**的观测概率可以相乘。记总次数为 $`n`$，正面次数为 $`k=\sum_i y_i`$。

```math
P(Y_i=y_i\mid p)=p^{y_i}(1-p)^{1-y_i},
```
```math
\mathcal L(p;y)=\prod_i p^{y_i}(1-p)^{1-y_i}
=p^k(1-p)^{n-k}.
```

若只记录次数，还有 $`\binom nk`$ 种排列。这个因子不含 $`p`$，不会改变峰的位置。对数严格递增，取完对数同样能找到最大值，还把许多小数的乘积变成了和。最大似然估计（MLE）选使观测最可能的参数。

```math
\ell(p)=k\log p+(n-k)\log(1-p),
```
```math
\ell'(p)=\frac{k}{p}-\frac{n-k}{1-p}
=\frac{k-np}{p(1-p)}.
```

当 $`0\lt{}k\lt{}n`$，导数在 $`k/n`$ 左边为正、右边为负，因此峰值在 $`k/n`$。三次里两次正面给 $`2/3`$。若全是正面，似然 $`p^n`$ 单调上升，最大值在边界 1，此时不能靠内部导数等于零来求解。

分类器让每个样本拥有自己的概率 $`p_i=\sigma(z_i)`$。其中 $`z_i=x_i^\top w+b`$ 是任意实数，$`\sigma(z)=1/(1+e^{-z})`$。给定输入和模型参数后，若标签条件独立，将联合对数似然取负再平均就得到二元交叉熵。

```math
\begin{aligned}
L_i&=-y_i\log p_i\\[0pt]
&\quad-(1-y_i)\log(1-p_i),\\[0pt]
L&=\frac{1}{n}\sum_i L_i.
\end{aligned}
```

把 $`\log p=z-\log(1+e^z)`$ 和 $`\log(1-p)=-\log(1+e^z)`$ 代进去，单项损失成为 $`\log(1+e^z)-yz`$，对 $`z`$ 求导得 $`\sigma(z)-y`$。直接计算 $`e^z`$ 仍可能溢出。代码用 `softplus` 稳定地计算 $`\log(1+e^z)`$，也避免了对已舍入成零的概率取对数。下一节把它推广到多个互斥类别。

<a name="prior"></a>

## 先验为什么会移动峰值

现在把 $`p`$ 当成未知的随机量。先验密度 $`\pi(p)`$ 表示看到本批数据之前的假设。后验密度把数据的支持程度也算进去。分母负责把整条曲线的面积调到 1，固定观测后与候选 $`p`$ 无关。

```math
\pi(p\mid y)=
\frac{\mathcal L(p;y)\pi(p)}
{\int_0^1 \mathcal L(u;y)\pi(u)\,du}.
```

Beta 分布在 $`(0,1)`$ 上的密度正比于 $`p^{a-1}(1-p)^{b-1}`$。与似然相乘，正反两种幂次分别相加，得到 $`{\mathrm{Beta}}(a+k,b+n-k)`$。最大后验估计（MAP）取后验峰的位置。用上面的求导步骤，若后验两个形状参数都大于 1，就有

```math
\hat p_{\rm MAP}=\frac{k+a-1}{n+a+b-2},\qquad
\mathbb E[p\mid y]=\frac{k+a}{n+a+b}.
```

把 $`n=3,k=2`$ 代回去。只按抛掷记录选峰值，得到 $`2/3`$。若先验取 $`a=b=2`$，求后验峰值时，分子多 1，分母多 2，得到 $`(2+1)/(3+2)=3/5=0.6`$。这相当于在求峰值时多算一次正面、一次反面。后验均值则是 $`(2+2)/(3+4)=4/7`$，它把整条曲线都考虑进去。

横轴上的每个点都是对正面概率的一次猜测。先在横轴上找 0.6 和三分之二，再往上找两条曲线的最高点。两条曲线各自把最高点缩到 1，只比较最高点的横坐标。

<!-- book:widget:likelihood -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/prob-1.png">
  <img src="../images/figures/prob-1.png" width="100%" alt="图 1.2-1　同一批投掷结果对应的两个最优点">
</picture>

**图 1.2-1　同一批投掷结果对应的两个最优点。** 三次投掷有两次正面。蓝线只用观测，峰在 2/3。绿线还考虑 Beta(2, 2) 先验，峰在 3/5。这里比较峰在横轴上的位置，曲线高度经过各自缩放。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#prob/prior)
<!-- /book -->

把正面次数从 2 改到 3，总次数保持 3。三次全是正面时，只看记录的估计变成 1。加入先验后，估计是 $`(3+1)/(3+2)=0.8`$。再把总次数改成 24、正面次数改成 16，两者分别是 $`16/24`$ 和 $`17/26`$。记录越多，这两次额外计数的影响越小。

<a name="gaussian"></a>

## 平方误差与权重惩罚怎么来的

回到房价。设 $`\bar x_i`$ 是包含常数 1 的特征列，$`w_*`$ 是理想线性均值的真实参数。独立同方差高斯噪声是我们对观测机制的**假设**。均值是给定特征后反复观测的平均值，方差是围绕均值的平方偏离的期望。

```math
Y_i=w_*^\top\bar x_i+\varepsilon_i,\qquad
\varepsilon_i\sim\mathcal N(0,\sigma^2).
```

理论噪声 $`\varepsilon_i=y_i-w_*^\top\bar x_i`$ 含有未知真值。用拟合出的 $`\hat w`$ 计算的是残差 $`r_i=y_i-\hat w^\top\bar x_i`$。若真实均值为 4、拟合均值为 2、观测为 3，两者分别是 $`-1`$ 和 $`+1`$。

把每个高斯密度相乘，取负对数，指数里的平方差变成和。对于固定正的 $`\sigma`$，首项不含 $`w`$，后面只是平方差之和乘一个正常数。

```math
-\ell(w)=n\log(\sigma\sqrt{2\pi})
+\frac{1}{2\sigma^2}\sum_i(y_i-w^\top\bar x_i)^2.
```

所以在这些假设下，最大似然等价于最小二乘。也可以直接选平方损失来惩罚大误差，使用它本身不能证明噪声服从高斯分布。若不同观测方差不同，平方差还要按精度 $`1/\sigma_i^2`$ 加权。

再假设每个要惩罚的系数独立服从零均值、方差 $`\tau^2`$ 的高斯先验。负对数先验贡献平方项。两边同乘 $`\sigma^2`$，丢掉与 $`w`$ 无关的常数后，得到

```math
J(w)=\frac12\|y-Xw\|_2^2+
\frac{\sigma^2}{2\tau^2}\|Mw\|_2^2.
```

若把偏置放在第一个坐标，$`M={\mathrm{diag}}(0,1,\ldots,1)`$ 会跳过偏置，$`M=I`$ 会连偏置一起收缩。读到按下标求和从 1 开始、矩阵却写完整单位阵的推导，先检查偏置是否叫 $`w_0`$。这两种写法此时给出不同的解。把数据项从和改成平均后，若想维持相同最优点，惩罚系数也要一起除以 $`n`$。

<a name="code"></a>

## 让不同参数一起接受检验

<!-- book:code:prob -->
<a name="code-prob"></a>

[查看源文件 `prob.py`](../../labs/solutions/prob.py)

```python
"""1.2 固定观测，比较不同参数下的对数似然。"""
import math
import torch


def bernoulli(y, a=2., b=2.):
    """一维非空 0/1 向量。给定 a,b>1，返回成功率的 MLE、MAP 与后验均值。"""
    if a<=1 or b<=1 or not y.numel() or not ((y==0)|(y==1)).all():
        raise ValueError("需二元观测与内部后验众数")
    k, n = y.double().sum(), y.numel()
    return k/n,(k+a-1)/(n+a+b-2),(k+a)/(n+a+b)


def gaussian_nll(y, means, sigma):
    """观测 y[N]，候选均值 means[M,N]，固定正标准差。每个候选返回总负对数似然 [M]。"""
    if sigma<=0 or y.ndim!=1 or means.ndim!=2 or means.shape[1]!=len(y):
        raise ValueError("检查标准差与候选维度")
    error = (y[None,:] - means)/sigma
    return .5*error.square().sum(-1) + len(y)*math.log(sigma*math.sqrt(2*math.pi))


def binary_nll(z, y):
    """同形分数与二元标签。稳定计算平均伯努利负对数似然。"""
    return (torch.nn.functional.softplus(z) - y*z).mean()
```

**预期输出 · 仅定义，不打印**

观测到 [1,1,0] 时，bernoulli 用默认先验依次给出最大似然估计 2/3、后验众数 3/5 和后验均值 4/7。
<!-- /book -->

`y[None,:]` 是一行固定观测，`means` 的每行代表一个模型对这批观测的均值预测。相减后得到 $`M\times N`$ 个误差，沿最后一轴相加得到 $`M`$ 个标量。把两行候选写成 `[[3.],[7.]]`，观测写成 `[3.]`，固定标准差 1，两个负对数似然的差应为 8。`softplus` 在很大的正分数处利用近似线性区间保持稳定。

<a name="practice"></a>

## 用四次观测区分三个估计量

给定四正零反与 $`{\mathrm{Beta}}(2,2)`$ 先验，分别写出 MLE、MAP、后验均值，再用图复核前两项。若换成四次来自同一份记录的重复复制，哪条乘积假设不再合理？

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 连续读数在 3 处的密度为 3.99。哪种解释合理？**

- A. 正好等于 3 的概率是 399%
- B. 窄区间的概率约为密度乘宽度
- C. 模型输出一定有错

<details>
<summary>核对答案与理由</summary>

**B**　密度随单位变化，在点上的值可以超过 1。区间概率由积分给出。

</details>

**2. 四正零反，先验 Beta(2,2)，MAP 为多少？**

- A. 1
- B. 5/6
- C. 6/8

<details>
<summary>核对答案与理由</summary>

**B**　后验为 Beta(6,2)，取峰得到 5/6。6/8 是后验均值。

</details>

**3. 观测 3，真实条件均值 4，拟合值 2。理论噪声与拟合残差是？**

- A. −1 和 +1
- B. +1 和 −1
- C. 均为 1

<details>
<summary>核对答案与理由</summary>

**A**　前者减真实条件均值，后者减估计值。只知道拟合结果一般算不出理论噪声。

</details>
<!-- /book -->

网页实现估计器。再写 `labs/unit/prob.py`，执行 `python -m labs.check prob`。给二分类器一对分数 $`1000,-1000`$，故意把标签都设错，检查平均损失还能否给出有限值。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-prob"></a>

#### 估计正面概率

输入非空的 0 和 1 列表，返回列表 [最大似然估计, Beta(2,2) 先验下的最大后验估计]。分别考虑全正和全负。

- y · 0 或 1 的非空列表

[最大似然估计, 最大后验估计]。

```python
def solve(y):
    # 记下成功次数与总次数。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#prob/ide/prob)

**两次成功**

输入　`[[1,1,0]]`

输出　`[0.666666667,0.6]`

记下成功次数与总次数。

<details>
<summary>逐步提示</summary>

1. 记下成功次数与总次数。
2. Beta(2,2) 的密度正比于 p(1−p)，两种结果各多一个幂。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**两次成功**

```json
{"input":[[1,1,0]],"expected":[0.666666667,0.6]}
```

记下成功次数与总次数。

**全是正面**

```json
{"input":[[1,1]],"expected":[1,0.75]}
```

Beta(2,2) 的密度正比于 p(1−p)，两种结果各多一个幂。

**没有成功**

```json
{"input":[[0,0,0]],"expected":[0,0.2]}
```

Beta(2,2) 的密度正比于 p(1−p)，两种结果各多一个幂。

**样本平衡**

```json
{"input":[[1,0,0,1]],"expected":[0.5,0.5]}
```

对称先验不会移动已经平衡的估计。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(y):
    k, n = sum(y), len(y)
    return [k/n, (k+1)/(n+2)]
```

</details>

**完整手写任务**　补全 [labs/unit/prob.py](../../labs/unit/prob.py)，从 仓库或练习包根目录运行 `python -m labs.check prob`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》概率与统计](https://d2l.ai/chapter_preliminaries/probability.html) 与 [线性回归](https://d2l.ai/chapter_linear-regression/linear-regression.html) 分别用于条件概率、期望和高斯似然对应的平方损失。
- [Stanford CS229 讲义](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) 讨论线性回归的概率解释与逻辑回归。这里额外区分了理论噪声、拟合残差和偏置惩罚。
- [StatLect 的 Beta 分布](https://www.statlect.com/probability-distributions/beta-distribution) 给出密度、均值和伯努利观测下的参数更新，供复核交互图的两条曲线。

<!-- book:footer -->
---

← 上一节 [1.1 矩阵、转置与广播](axes.md)　·　[全书目录](../../README.md#contents)　·　下一节 [1.3 Softmax 与交叉熵](softmax.md) →
<!-- /book -->

# 2.3　从梯度下降到 AdamW

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-adam)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#adam)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#adam/ide)

建议先读　[2.2 反向传播与计算图](bp.md)

<details>
<summary>本节目录</summary>

- [01　第一条轨迹为什么来回摆](#sgd)
- [02　动量里存的是梯度还是位移](#momentum)
- [03　怎样让不同坐标有不同尺度](#moments)
- [04　偏差修正究竟在修什么](#bias)
- [05　加进损失的 L2 与独立权重衰减](#decay)
- [06　拿网页题里的数走两步](#steps)
- [07　加练，NAdam 怎样组合两种想法](#nadam)
- [08　判断一次更新有没有走错方向](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

假设一个参数只要稍微一动，损失就变化很大，另一个参数却很迟钝。两个方向都用同一个学习率，会发生什么？先手算一次普通梯度下降，再看动量和 AdamW 怎样改变这一步。

<a name="sgd"></a>

## 第一条轨迹为什么来回摆

设 $`w=(x,y)`$ 是两个待调参数。教学目标函数 $`L(x,y)=(x^2+10y^2)/2`$ 在原点取得最小值。对两个坐标分别求偏导，梯度为 $`(x,10y)`$。下面把第 $`t`$ 次更新前算出的梯度记为 $`g_t`$。沿负梯度按学习率 $`\eta`$ 走一步，

```math
w_t=w_{t-1}-\eta g_t,\qquad
x_t=(1-\eta)x_{t-1},\quad y_t=(1-10\eta)y_{t-1}.
```

从 $`(3,1.5)`$ 开始，$`\eta=0.18`$，更新后为 $`(2.46,-1.2)`$。横坐标保留原值的 82%，纵坐标乘上 $`-0.8`$，每步都穿过横轴。若 $`\eta=0.21`$，纵坐标每次乘 $`-1.1`$，它离零的距离每一步都增加 10%，最终会使损失发散。这里每走一步，两坐标用的是同一个学习率。纵向曲率更大，跨得太远时，沿负梯度走也可能让损失上升。

纵向曲率 10 让该坐标每步乘 $`1-10\eta`$。绝对值小于 1 才收缩，故 $`0\lt{}\eta\lt{}0.2`$，超过 0.1 后还会交替换符号。

训练时目标通常是 $`N`$ 个样本损失的平均。用全部数据求梯度叫批量梯度下降。随机梯度下降（SGD）用抽出的样本估计它，实践中通常是一小批。若固定当前参数、均匀抽取 $`B`$ 条样本且不按结果偏选，批平均梯度的期望等于全数据梯度。

```math
g_t=\frac1B\sum_{i\in\mathcal B_t}\nabla_w\ell_i(w_{t-1}).
```

后面画轨迹时，我们在各自的当前位置直接算出梯度，排除抽样噪声，单独观察更新规则的作用。

<a name="momentum"></a>

## 动量里存的是梯度还是位移

梯度有时左右摇摆，有时连续几批都指向同一侧。指数移动平均（EMA）用一个参数 $`\beta\in[0,1)`$ 保留历史。为方便与 Adam 对照，本节动量曲线采用

```math
m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad
w_t=w_{t-1}-\eta m_t.
```

从 $`m_0=0`$ 出发，前三步展开为 $`m_3=(1-\beta)(g_3+\beta g_2+\beta^2g_1)`$。越早的项乘上的 $`\beta`$ 越多。取 $`\beta=0.5`$，梯度依次为 $`2,-2,2`$，得到 $`m_1=1,m_2=-0.5,m_3=0.75`$。若三步全为 2，则第三步变成 1.75。交替项部分抵消，一致方向可逐渐积累。

另一个常见约定先算速度 $`v_t=\beta v_{t-1}-\eta g_t`$，再加到参数上。这里 $`v_t`$ 已经包含负号和步长，而且当前梯度前没有 $`1-\beta`$。在零初始化、恒定学习率下，要匹配上面的 EMA 轨迹，速度式中的学习率应取 $`\eta_{\rm EMA}(1-\beta)`$。对照框架时还要检查第一步的缓冲区如何初始化。

Nesterov 的直觉是预先看动量准备把你带到哪里，再在那里计算梯度。例如用速度约定，可先算 $`\tilde w=w+\beta v`$，取 $`g=\nabla L(\tilde w)`$，再按 $`v\leftarrow\beta v-\eta g,\ w\leftarrow w+v`$ 更新。代码中也常在变换后的变量上计算等价或相近的更新，比较前要固定约定。

从零开始，第三步的累积量为 $`g_3+\beta g_2+\beta^2g_1`$。指数平均版还乘 $`1-\beta`$。要让位移相同，平均版学习率要除以 $`1-\beta`$。

<a name="moments"></a>

## 怎样让不同坐标有不同尺度

若一个特征几乎每次都有很大的梯度，另一个特征偶尔才有小梯度，统一步长可能很难兼顾。AdaGrad 累加每个坐标的历史梯度平方，更新时除以累加量的平方根。它只增不减。RMSProp 改为移动平均，较早的大梯度会逐渐淡出。

Adam 同时跟踪方向和尺度。对一份形状为 $`D\times K`$ 的权重，$`g,m,v`$ 各自都是 $`D\times K`$。平方、开方、除法都是逐元素操作，不构造不同参数之间的相关矩阵。

```math
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
```
```math
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
```

一阶矩对应 $`\mathbb E[g]`$，二阶原点矩对应 $`\mathbb E[g^2]`$。方差为 $`\mathbb E[g^2]-(\mathbb E[g])^2`$。恒定为 2 的梯度没有波动，方差为 0，但二阶矩为 4。这是分母仍能提供尺度的原因。

两个坐标的梯度恒为 1 和 10，除以各自均方根后都接近 1。二阶原点矩是平方的平均，减去均值的平方才是方差。

<a name="bias"></a>

## 偏差修正究竟在修什么

把 $`m_0=0`$ 代入递推。若前几步梯度的期望近似为同一个 $`\mu`$，就有

```math
\mathbb E[m_t]=(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}\mu
=(1-\beta_1^t)\mu.
```

权重之和从零逐渐靠近 1。第二个移动平均也有同样的问题，于是先校正，再更新。

```math
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
d_t=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
```

修正消除的是零初始化引入的权重缺口。训练中参数变化，梯度分布也会变，不能由此断言整个比值是某个固定真值的无偏估计。$`\epsilon`$ 放在根号外，防止分母为零。若放在根号内，对小梯度会产生不同数值。

首步梯度取 2，两个衰减率取 0.9 和 0.999，原始矩为 0.2、0.004。分别除以 0.1、0.001 得 2、4。权重总和 $`(1-\beta)(1+\cdots+\beta^{t-1})=1-\beta^t`$。

<a name="decay"></a>

## 加进损失的 L2 与独立权重衰减

把 $`\lambda\|w\|^2/2`$ 放进目标，梯度增加 $`\lambda w`$。对没有动量的普通 SGD，

```math
w-\eta(g+\lambda w)=(1-\eta\lambda)w-\eta g.
```

在这个条件下两种写法一致。若把 $`g+\lambda w`$ 送进 Adam，$`\lambda w`$ 会同时进入两个历史统计量，再接受逐坐标缩放。AdamW 将收缩直接作用在旧参数上，把任务梯度留给两份矩。

```math
\boxed{w_t=(1-\eta_t\lambda)w_{t-1}-\eta_t d_t}.
```

看一个反例。令 $`w=2`$、$`\lambda=0.1`$、$`\eta=0.01`$，任务梯度为一个明确的零张量，两份历史矩也为零。AdamW 只收缩，结果为 $`1.998`$。耦合 L2 的 Adam 首步收到 0.2，经偏差修正后方向约为 $`0.2/0.2=1`$，结果约为 $`1.99`$。若框架中 `grad is None`，该参数可能被整步跳过，这又与传入零张量不同。

首步修正后 $`\hat m=g,\hat v=g^2`$。若把正则梯度并进去，分子和分母都用 $`g+\lambda w`$。解耦时只用 g 算自适应步，再单独减 $`\eta\lambda w`$。

现在回到开头的两个参数。图上一个点就是一组参数 $`(x,y)`$，同一条虚线上的点损失相同。起点 $`(3,1.5)`$ 的梯度是 $`(3,15)`$，三种方法的学习率都取 0.18，历史量从 0 开始。只比较第一步的纵坐标就能看到区别。

| 更新规则 | 第一步怎样算 $`y`$ | 新的 $`y`$ |
|---|---|---:|
| SGD | $`1.5-0.18\times15`$ | $`-1.2`$ |
| 动量，旧量权重 0.5 | $`1.5-0.18\times7.5`$ | $`0.15`$ |
| AdamW，衰减系数 0.1 | $`1.5(1-0.18\times0.1)-0.18\times1`$ | 约 $`1.293`$ |

动量第一次只纳入一半梯度。AdamW 的两份矩修正后是 15 和 225，忽略分母里的小量，方向就是 $`15/\sqrt{225}=1`$。把更新次数调到 1，核对每对坐标的第二个数。

<!-- book:widget:canyon -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/adam-1.png">
  <img src="../images/figures/adam-1.png" width="100%" alt="图 2.3-1　等高线上三种参数更新轨迹">
</picture>

**图 2.3-1　等高线上三种参数更新轨迹。** 起点是 (3, 1.5)。蓝线表示普通 SGD，第一步就越过横轴。橙线带动量，绿线用 AdamW。图中每条线都走了七步，比较时要同时看两个坐标。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#adam/decay)
<!-- /book -->

再看第 7 步。蓝线每步都穿过横轴，带动量的那条线换向时还受到上几步的影响。图上的终点只能比较这组参数下的七次更新。

<a name="steps"></a>

## 拿网页题里的数走两步

取 $`\beta_1=0.5,\beta_2=0.75,\epsilon=10^{-8}`$，仍用 $`\eta=0.01,\lambda=0.1`$。初值 2，梯度先为 2，后为 $`-2`$。

| 步 | $`m_t`$ | $`v_t`$ | $`\hat m_t`$ | $`\hat v_t`$ | 参数 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 未定义 | 未定义 | 2 |
| 1 | 1 | 1 | 2 | 4 | 约 1.988 |
| 2 | $`-0.5`$ | 1.75 | $`-2/3`$ | 4 | 约 1.989345 |

第二步保留的是 $`m_1=1,v_1=1`$。更新为 $`m_2=0.5(1)+0.5(-2)=-0.5`$，$`v_2=0.75(1)+0.25(4)=1.75`$。修正后的方向约为 $`-1/3`$。权重收缩约 0.001988，梯度更新增加约 0.003333，合起来才是表中最后的值。

<!-- book:code:adam -->
<a name="code-adam"></a>

[查看源文件 `adam.py`](../../labs/solutions/adam.py)

```python
"""2.3 纯函数版本，输入均为更新前的状态。"""
import torch


def momentum(w, g, v, lr, beta):
    """EMA 型动量 v=beta*v+(1-beta)*g。返回 (新参数, 未修正动量)。"""
    v = beta*v + (1-beta)*g
    return w-lr*v,v


def adamw(w, g, m, v, t, lr, betas=(.9,.999), eps=1e-8, decay=.01):
    """按元素更新。步数 t 从 1 开始，epsilon 在根号外。返回新参数、未修正的 m、v。"""
    if t<1:
        raise ValueError("t 从 1 开始")
    b1,b2 = betas
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g.square()
    mhat = m/(1-b1**t)
    vhat = v/(1-b2**t)
    step = mhat/(vhat.sqrt()+eps)
    return (1-lr*decay)*w-lr*step,m,v
```

**预期输出 · 仅定义，不打印**

初始参数为 1，两项历史统计量为 0。第一步梯度为 2、学习率为 0.1 时，adamw 按默认设置返回约 0.899 的新参数和未修正的两项统计量 0.2、0.004。
<!-- /book -->

`t` 代表该参数完成的更新序号，从 1 算起。只存 `m,v`，下一轮不能把带帽的修正量喂回递推。这里手算的是学习率 0.01 的单个参数。若要复核前面的二维轨迹，把学习率换回 0.18，梯度换成每一步的 $`(x,10y)`$，其余 AdamW 超参数不变。含起点的 21 个坐标可在练习包 `projects/illustrations/valley.json` 中逐个核对。

第二步的两个修正分母分别是 $`1-0.5^2=0.75`$ 和 $`1-0.75^2=0.4375`$。先各自做除法，再给第二个结果开方。

<a name="nadam"></a>

## 加练，NAdam 怎样组合两种想法

如果希望一阶方向里同时体现当前梯度和预期动量，可以读 NAdam。不同实现的动量日程有差别。下面按 PyTorch 的 NAdam 定义取 `weight_decay=0`，把 Adam 的两份矩原样维护，额外记录系数的累计乘积 $`P_0=1`$，$`\psi`$ 是动量调度参数。

```math
\mu_t=\beta_1(1-0.5\cdot0.96^{t\psi}),\qquad P_t=P_{t-1}\mu_t,
```
```math
\tilde m_t=\frac{\mu_{t+1}m_t}{1-P_t\mu_{t+1}}
+\frac{(1-\mu_t)g_t}{1-P_t}.
```

每步计算 $`\mu_t,\mu_{t+1}`$，只把 $`P_t`$ 存到下一步。使用 $`\tilde m_t`$ 替代 $`\hat m_t`$，分母仍用 $`\sqrt{\hat v_t}+\epsilon`$。第二项显式保留新梯度的信息。不要在 AdamW 更新后再额外套一次普通动量，那会再次引入一层历史累计。

把动量系数固定为 $`\beta`$，本节前瞻分子简化为 $`\beta m_t/(1-\beta^{t+1})+(1-\beta)g_t/(1-\beta^t)`$。系数随步变化时，连续相乘的 $`\beta^t`$ 变成 $`\prod_{k=1}^t\mu_k`$。调度中的常数是经验选择。

<a name="practice"></a>

## 判断一次更新有没有走错方向

把第二步梯度改为 0，先算 $`m_2,v_2`$。它们应为 0.5 和 0.75。解释为什么即使这一批任务梯度为 0，参数仍可能因为旧动量和衰减一起变化。再考虑注册为冻结参数且梯度为 `None` 的情况。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 梯度一直为 2。二阶原点矩和方差分别是多少？**

- A. 0 和 4
- B. 4 和 0
- C. 4 和 4

<details>
<summary>核对答案与理由</summary>

**B**　二阶矩不减均值平方。没有波动仍然可能有非零尺度。

</details>

**2. AdamW 当前任务梯度为零张量，旧动量非零，参数一定只发生衰减吗？**

- A. 一定
- B. 整个参数会被跳过
- C. 仍可能有动量更新

<details>
<summary>核对答案与理由</summary>

**C**　一阶矩保留上一步信息。零张量与缺少梯度不是同一情况。

</details>

**3. 网页例子第一步完成后，下一步应读取哪两个状态？**

- A. 1 和 1
- B. 2 和 4
- C. 0 和 0

<details>
<summary>核对答案与理由</summary>

**A**　带帽的修正值只用于算当步更新，递推输入是未修正值。

</details>
<!-- /book -->

网页题只写一个标量的更新，随后在 `labs/unit/adam.py` 写张量版本。运行 `python -m labs.check adam`，逐步对照框架的参数值和两份状态。下一节解释梯度过大时在哪一步裁剪，以及为什么学习率需要按真正发生的更新计数。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-adam"></a>

#### 一步 AdamW

对单个参数执行第 t 步。输入更新前的参数 w、梯度 g 及未修正的 m、v。两个衰减系数为 0.5 和 0.75，学习率 0.01，权重衰减 0.1，分母加 1e-8。返回 [新参数, 新 m, 新 v]。

- w · 当前参数值
- g · 当前任务梯度
- m · 旧一阶矩
- v · 非负的旧二阶矩
- t · 从 1 开始的更新序号

[新参数, 未修正的一阶矩, 未修正的二阶矩]。

```python
import math

def solve(w, g, m, v, t):
    # 先得到当前的两个移动平均，再分别除以对应的偏差修正因子。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#adam/ide/adam)

**第一步偏差修正**

输入　`[2,2,0,0,1]`

输出　`[1.988,1,1]`

先得到当前的两个移动平均，再分别除以对应的偏差修正因子。

<details>
<summary>逐步提示</summary>

1. 先得到当前的两个移动平均，再分别除以对应的偏差修正因子。
2. 衰减只作用于旧参数。使用修正量计算步长，返回未修正的状态。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**第一步偏差修正**

```json
{"input":[2,2,0,0,1],"expected":[1.988,1,1]}
```

先得到当前的两个移动平均，再分别除以对应的偏差修正因子。

**第二步梯度变号**

```json
{"input":[1.988,-2,1,1,2],"expected":[1.989345333,-0.5,1.75]}
```

衰减只作用于旧参数。使用修正量计算步长，返回未修正的状态。

**只有权重衰减**

```json
{"input":[2,0,0,0,1],"expected":[1.998,0,0]}
```

衰减只作用于旧参数。使用修正量计算步长，返回未修正的状态。

**负参数也要向零收缩**

```json
{"input":[-5,0,0,0,1],"expected":[-4.995,0,0]}
```

衰减因子乘原参数，负数向 0 靠拢。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(w, g, m, v, t):
    m = .5*m + .5*g
    v = .75*v + .25*g*g
    step = m/(1-.5**t)/(math.sqrt(v/(1-.75**t))+1e-8)
    return [.999*w-.01*step, m, v]
```

</details>

**完整手写任务**　补全 [labs/unit/adam.py](../../labs/unit/adam.py)，从 仓库或练习包根目录运行 `python -m labs.check adam`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Sutskever 等关于初始化和动量的研究](https://www.cs.toronto.edu/~hinton/absps/momentum.pdf) 与 [PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) 用于区分速度、动量缓冲和 Nesterov 约定。
- [Adam，算法 1](https://arxiv.org/pdf/1412.6980) 和 [Decoupled Weight Decay Regularization](https://arxiv.org/pdf/1711.05101) 提供偏差修正与解耦的依据。这里固定同一零任务梯度展示差异。
- [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 用于核对更新次序和稳定项位置。[PyTorch NAdam](https://docs.pytorch.org/docs/stable/generated/torch.optim.NAdam.html) 用于加练的动量日程与累计乘积。

<!-- book:footer -->
---

← 上一节 [2.2 反向传播与计算图](bp.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.4 调度、裁剪与正则化](schedule.md) →
<!-- /book -->

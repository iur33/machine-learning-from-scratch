# 1.4　熵、KL 散度与知识蒸馏

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 1 章　数学与机器学习](../../README.md#chapter-1)　·　[代码](#code-kl)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#kl)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#kl/ide)

建议先读　[1.3 Softmax 与交叉熵](softmax.md)

<details>
<summary>本节目录</summary>

- [01　一个答案里有多少意外](#surprise)
- [02　换一套预测，额外损失是多少](#cross)
- [03　每一项可以为负，整体为什么非负](#proof)
- [04　教师把什么交给学生](#teacher)
- [05　软损失为什么乘温度平方](#square)
- [06　写出方向明确的实现](#code)
- [07　把方向写到纸上](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

假设一位老师把一张图判为猫的概率定为 90%，判为狗的概率定为 10%。学生只给狗留了 1%。他们选的答案相同，学生还漏掉了什么？如果只看它们选出的第一名，这个差距就会被完全忽略。

<a name="surprise"></a>

## 一个答案里有多少意外

给定同一张图，随机变量 $`Y`$ 表示类别。下面先假设我们知道它的离散分布 $`P`$。后面把 $`P`$ 换成教师的预测时，它只是一个训练目标，教师也可能出错。记各类别概率为 $`p_i`$，模型猜测为 $`q_i`$。固定分布后，$`q_i`$ 是模型给某个类别的概率。观察到 $`i`$ 后，比较不同模型时，同一个量又是这次观测的似然。

一次发生概率为 $`p`$ 的事件带来 $`-\log p`$ 的信息量。为什么这样量？必然发生的事对应 0，越稀有的事数值越大。两个独立事件的联合概率相乘，取对数后信息量相加。用自然对数，单位叫 nat。换为以 2 为底，单位变成 bit。

如果 $`P=(0.9,0.1)`$，看到第一类的信息量为 $`-\log0.9\approx0.1054`$，第二类约为 $`2.3026`$。每次观察只得到其中一个数。长期平均要按各自出现的频率加权，得到**熵**。

```math
H(P)=\mathbb E_{Y\sim P}[-\log p_Y]
=-\sum_i p_i\log p_i.
```

上例为 $`0.9\times0.1054+0.1\times2.3026\approx0.3251`$。必然出现一个类别时熵为 0，两类等可能时为 $`\log 2\approx0.6931`$。约定 $`0\log0=0`$，理由是 $`x\log x`$ 在 $`x`$ 从正侧趋向零时也趋向零。

离散期望 $`\mathbb E_P[g(Y)]=\sum_i p_i g(i)`$。取 $`g(i)=-\ln p_i`$，外面的概率管“多常看到”，对数里的概率决定“看到一次有多意外”。

<a name="cross"></a>

## 换一套预测，额外损失是多少

设老师给猫、狗的概率是 $`P=(0.90,0.10)`$，学生给的是 $`Q=(0.99,0.01)`$。想象按老师的分布抽 100 次，平均会有 10 次抽到狗。每次抽到狗，学生都只给它 0.01 的概率。这 10 次很低的评分会怎样影响平均损失？

观测依然来自 $`P`$，你却拿 $`Q`$ 给它们打分。把期望里面的对数换掉，外面的权重保持原样，就是**交叉熵**。两者相减得到 Kullback–Leibler 散度，简称 KL。

```math
H(P,Q)=-\sum_i p_i\log q_i,
```
```math
H(P,Q)-H(P)=
\sum_{i:p_i\gt{}0}p_i\log\frac{p_i}{q_i}
=D_{\rm KL}(P\Vert Q).
```

学生给出 $`Q=(0.99,0.01)`$，交叉熵为 $`-0.9\log0.99-0.1\log0.01\approx0.4696`$。减去老师的熵 0.3251，得到 $`D_{\rm KL}(P\Vert Q)\approx0.1445`$。

将两项合并，$`-\sum_i p_i\ln q_i+\sum_i p_i\ln p_i=\sum_i p_i\ln(p_i/q_i)`$。左边的分布 P 决定哪些事件权重大，交换 P 和 Q 通常会改变结果。

换方向时有两处要换。现在按学生给出的概率做平均，每一项的概率比也要倒过来。猫这一项是 $`0.99\log(0.99/0.9)\approx0.09436`$，狗这一项是 $`0.01\log(0.01/0.1)\approx-0.02303`$。两项相加，$`D_{\rm KL}(Q\Vert P)\approx0.07133`$。单项可以为负，总和仍然非负。狗在第一次平均里占 10%，第二次只占 1%，所以两个方向给出的代价不同。

| 固定的目标 | 预测 | 交叉熵 | KL |
|---|---|---|---|
| $`(1,0)`$ | $`(0.8,0.2)`$ | $`-\log0.8`$ | 同左 |
| $`(0.9,0.1)`$ | 与目标相同 | 约 $`0.3251`$ | $`0`$ |
| $`(0.9,0.1)`$ | $`(1,0)`$ | $`+\infty`$ | $`+\infty`$ |
| $`(1,0)`$ | $`(0.9,0.1)`$ | $`-\log0.9`$ | 同左 |

目标有质量而预测为零时，预测声称一件会发生的事绝不可能发生，损失为无穷。代码中若偷偷把每个概率下限截成一个小数，就改变了问题。使用有限 logits 时，直接计算对数概率可以避开一部分数值下溢。

图中的每一条横条都从左到右排猫、狗两类概率。先看 $`H(P)`$ 和 $`H(P,Q)`$，再看它们的差。点“交换 P 与 Q”时，留意用来做平均的那份概率也换了。

<!-- book:widget:divergence -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/kl-1.png">
  <img src="../images/figures/kl-1.png" width="100%" alt="图 1.4-1　交换两份分布后的 KL 散度">
</picture>

**图 1.4-1　交换两份分布后的 KL 散度。** 按猫、狗的顺序，P 给狗 10%，Q 只给 1%。按 P 加权，交叉熵 0.470 减去熵 0.325，得到约 0.1445（用未舍入的值计算）。交换方向后只有约 0.0713。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#kl/cross)
<!-- /book -->

再把两份分布调成完全相同。KL 会变成 0，但交叉熵仍等于这份分布自己的熵。

<a name="proof"></a>

## 每一项可以为负，整体为什么非负

对 $`u\gt{}0`$，函数 $`u-1-\log u`$ 的导数是 $`1-1/u`$，它在 $`u=1`$ 取得最小值 0。于是 $`-\log u\ge 1-u`$。把 $`u=q_i/p_i`$ 代入，先假定在 $`P`$ 的所有正概率位置上 $`q_i`$ 也为正。记这些位置的集合为 $`S`$。

$`u-1-\ln u`$ 在 1 左侧递减、右侧递增，最小值为零。取 $`u=q_i/p_i`$，得 $`p_i\ln(p_i/q_i)\ge p_i-q_i`$。在 P 为正的项上求和，右侧为 $`1-\sum_{p_i\gt{}0}q_i\ge0`$。若其中某个 q 为零，散度为正无穷。

```math
D_{\rm KL}(P\Vert Q)
\ge\sum_{i\in S}p_i(1-q_i/p_i)
=1-\sum_{i\in S}q_i\ge0.
```

最后一步来自概率总和为 1。只有所有有质量的位置都匹配且其余位置没有额外质量时才能取等号。单次样本可能给出负的 $`\log(p_i/q_i)`$。例如上面的猫给出 $`\log(0.9/0.99)\lt{}0`$，这与整个期望非负相容。[第 8.1 节](ppo.md) 用同一个不等式构造逐样本也非负的估计量。

> 当目标分布固定时，交叉熵和 KL 只差常数 $`H(P)`$，对模型参数的梯度相同。如果目标本身依赖正在更新的参数，先检查这个常数是否还真是常数。

<a name="teacher"></a>

## 教师把什么交给学生

假设正确标签是猫。两位教师都给猫 0.8，剩余概率一位分给狗 0.19、车 0.01，另一位正好相反。只看硬标签，学生不知道老师觉得更容易混淆哪一类。知识蒸馏让学生额外学习教师给出的整行概率，常用来把较大模型的部分行为转给小模型。

对每个输入，教师分数 $`a`$ 和学生分数 $`z`$ 都有 $`C`$ 个分量，类别必须一一对齐。温度 $`T`$ 同时作用于两边。

```math
p_T={\mathrm{softmax}}(a/T),\qquad
q_T={\mathrm{softmax}}(z/T).
```

直接检查公式。若两个分数为 $`(\log4,0)`$，概率比为 $`4^{1/T}`$。

| $`T`$ | 概率比 | 第一类概率 |
|---|---|---|
| $`0.5`$ | $`16:1`$ | $`16/17`$ |
| $`1`$ | $`4:1`$ | $`4/5`$ |
| $`2`$ | $`2:1`$ | $`2/3`$ |

按 $`z/T`$ 的定义，正温度越高，分布越平。若看到相反说法，先确认对方用的是乘数还是除数。有的文献把 $`1/T`$ 叫逆温度。在完全相同的分数上，调温不会改变均匀分布。

<a name="square"></a>

## 软损失为什么乘温度平方

令 $`\alpha`$ 表示模仿教师的权重，取值在 0 和 1 之间。硬标签项在温度 1 下计算，教师项在较高温度下计算。冻结教师，写出常见的目标。

```math
L=(1-\alpha)H(y,q_1)
+\alpha T^2D_{\rm KL}(p_T\Vert q_T).
```

暂时去掉 $`T^2`$。按 [Softmax 求导](softmax.md#limits)，学生第 $`i`$ 个原始分数收到的软项导数为 $`(q_{T,i}-p_{T,i})/T`$。这是第一个 $`1/T`$。第二个来自概率差本身。对一组分数同时减均值，令 $`s_i=z_i-\bar z`$。当 $`T`$ 相对分数差足够大，$`e^{s_i/T}\approx1+s_i/T`$，所有 $`s_i`$ 相加为零，分母一阶近似为 $`C`$。

固定教师后，教师熵对学生求导为零。先利用平移不变性减去均值。温度足够高时，$`e^{s_i/T}\approx1+s_i/T`$，而 $`\sum_i s_i=0`$，分母近似 C。师生概率差缩小约一阶，再乘内层导数 $`1/T`$，梯度便按 $`1/T^2`$ 缩小。

```math
q_{T,i}\approx\frac1C+\frac{z_i-\bar z}{CT},\qquad
p_{T,i}\approx\frac1C+\frac{a_i-\bar a}{CT}.
```
```math
\frac{q_{T,i}-p_{T,i}}{T}
\approx\frac{(z_i-\bar z)-(a_i-\bar a)}{CT^2}.
```

所以乘 $`T^2`$ 能在高温近似下补偿梯度缩小。它不能保证每个温度下的梯度范数精确不变，也不会修正教师偏差。温度非常高时，即使梯度量级可控，目标强调的信息也会变化。

<a name="code"></a>

## 写出方向明确的实现

<!-- book:code:kl -->
<a name="code-kl"></a>

[查看源文件 `kl.py`](../../labs/solutions/kl.py)

```python
"""1.4 教师分布作为目标。概率为零时按支持集定义处理。"""
import torch


def information(p, q):
    """离散概率向量 [C]，返回 H(p)、H(p,q)、KL(p||q)。自然对数，允许无穷大。"""
    for a in (p,q):
        if a.ndim!=1 or a.shape!=p.shape or (a<0).any() or not torch.isclose(a.sum(),a.new_tensor(1.)):
            raise ValueError("检查两份分布")
    active=p>0
    h=-(p[active]*p[active].log()).sum()
    cross=-(p[active]*q[active].log()).sum()
    return h,cross,cross-h


def distill(student, teacher, temp):
    """[B,C] 学生与教师的分数。返回按样本平均、乘温度平方的教师到学生 KL。"""
    if temp<=0 or student.shape!=teacher.shape:
        raise ValueError("检查温度和类别轴")
    log_q=(student/temp).log_softmax(-1)
    log_p=(teacher.detach()/temp).log_softmax(-1)
    return temp**2 * (log_p.exp()*(log_p-log_q)).sum(-1).mean()
```

**预期输出 · 仅定义，不打印**

两份分布都是 [0.5,0.5] 时，information 算出的熵和交叉熵都约为 0.693。交叉熵减去熵，得到的 KL 散度为 0。
<!-- /book -->

`information` 只在 $`P\gt{}0`$ 的位置取对数。`distill` 的输入有 $`B`$ 行，每行 $`C`$ 个分数。`teacher.detach()` 切断教师的梯度路径，`sum(-1)` 先对类别求和，`mean()` 再平均样本。用框架接口时，`F.kl_div(log_q, log_p.exp(), reduction="batchmean")` 算的是教师到学生方向。接口先接模型的对数预测，书面公式先写目标。若要连同硬标签训练，还要按上式把两项加起来。

`active = p > 0` 逐项产生真假值，`p[active]` 只取真项，避免直接算零乘负无穷。若对应的 q 为零，应保留正无穷这个结果。

`detach()` 截断教师侧梯度，未积累过梯度的教师叶子应保持 `grad is None`。对 `[N,C]` 用 `batchmean` 只除 N，`mean` 还会除 C。

若两种语言模型的分词方式不同，同一下标未必对应同一词元。直接逐列对齐可能没有意义。一个可行的替代实验是让教师生成一段文本，学生用自己的分词器处理，再做 [监督微调](sft.md)。它学到的是选中的序列，保留的信息和全分布蒸馏不同。

分词器把文本切成词元并赋予编号。同一编号若代表不同内容，就不能直接逐列比较。手算正向散度时，$`\tfrac12\ln(2/3)+\tfrac12\ln2=\tfrac12\ln(4/3)`$。

<a name="practice"></a>

## 把方向写到纸上

计算 $`P=(1/2,1/2)`$ 与 $`Q=(3/4,1/4)`$ 的两种 KL。先预测哪种大，再按定义相加。正向应为 $`\tfrac12\log(4/3)`$，反向为 $`\tfrac34\log(3/2)+\tfrac14\log(1/2)`$。不要把其中的负项裁成零。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. P=(0.5,0.5)，Q=P。交叉熵和 KL 分别是多少？**

- A. 都为零
- B. 交叉熵为 ln 2，KL 为零
- C. 交叉熵为零，KL 为 ln 2

<details>
<summary>核对答案与理由</summary>

**B**　分布完全一致，额外代价为零，目标自身仍有不确定性。

</details>

**2. 教师在某一类给了正概率，学生给出精确的 0。教师到学生的 KL 怎样？**

- A. 无穷大
- B. 0
- C. 删掉这一类即可

<details>
<summary>核对答案与理由</summary>

**A**　目标支持集中的每一类都需要预测赋予正质量，反方向的条件不同。

</details>

**3. 分数为 (ln 4,0)，温度从 1 增到 2。第一类概率变成多少？**

- A. 16/17
- B. 4/5
- C. 2/3

<details>
<summary>核对答案与理由</summary>

**C**　指数比从 4 降为 2，按比例分配得到 2/3。这里温度作为除数。

</details>
<!-- /book -->

网页先实现支持集上的求和。再写 `labs/unit/kl.py`，运行 `python -m labs.check kl`。核对零概率、教师冻结和梯度方向。下一节换一个问题，模型的概率即使很接近真实分布，哪个阈值才适合实际决策？

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-kl"></a>

#### 按正确的方向计算 KL

输入两个等长的概率列表 p、q，q 均为正数。返回从 p 到 q 的 KL 散度，使用自然对数。p 中为零的项按零计。

- p · 目标分布，允许零
- q · 每项均为正的预测分布

目标到预测的 KL 散度，单位 nat。

```python
import math

def solve(p, q):
    # 按 p 的权重取期望。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#kl/ide/kl)

**小概率低估**

输入　`[[0.9,0.1],[0.99,0.01]]`

输出　`0.144479347`

按 p 的权重取期望。

<details>
<summary>逐步提示</summary>

1. 按 p 的权重取期望。
2. 跳过 p=0 的项，不要对 0 取对数。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**小概率低估**

```json
{"input":[[0.9,0.1],[0.99,0.01]],"expected":0.144479347}
```

按 p 的权重取期望。

**确定性目标**

```json
{"input":[[1,0],[0.5,0.5]],"expected":0.693147181}
```

跳过 p=0 的项，不要对 0 取对数。

**分布相同**

```json
{"input":[[0.2,0.3,0.5],[0.2,0.3,0.5]],"expected":0}
```

跳过 p=0 的项，不要对 0 取对数。

**方向反转**

```json
{"input":[[0.99,0.01],[0.9,0.1]],"expected":0.07133122707634122}
```

换方向要重新加权，并重新计算比值。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(p, q):
    return sum(a*math.log(a/b) for a,b in zip(p,q) if a>0)
```

</details>

**完整手写任务**　补全 [labs/unit/kl.py](../../labs/unit/kl.py)，从 仓库或练习包根目录运行 `python -m labs.check kl`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》熵、交叉熵与 KL](https://d2l.ai/chapter_mdl-information-theory/mdl-information-theory.html) 用于信息量、期望和交叉熵分解。这里另用支持集把零概率情况写出。
- [Hinton 等，Distilling the Knowledge in a Neural Network，§2](https://arxiv.org/pdf/1503.02531) 说明温度、软目标和高温时的梯度缩放。本节按中心化分数补出一阶展开。
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) 用来核对对数输入、参数方向与按批归约。

<!-- book:footer -->
---

← 上一节 [1.3 Softmax 与交叉熵](softmax.md)　·　[全书目录](../../README.md#contents)　·　下一节 [1.5 分类评估与数据泄漏](metric.md) →
<!-- /book -->

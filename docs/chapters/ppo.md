# 8.1　从 TRPO 到 PPO：为什么要取较小值

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-ppo)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#ppo)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#ppo/ide)

建议先读　[7.5 Actor-Critic 与 GAE](gae.md)　·　[1.4 熵、KL 与知识蒸馏](kl.md)

<details>
<summary>本节目录</summary>

- [01　为什么需要一份旧策略](#why)
- [02　从真实改进量走到可计算的替代目标](#trpo)
- [03　PPO-Clip 具体改变了哪一段](#clip)
- [04　概率比和梯度怎样接起来](#gradient)
- [05　用两种比例检查实现](#code)
- [06　从一项损失到一轮 PPO](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

旧模型用 0.2 的概率选了一个词，更新后这个概率变成 0.3，比例为 1.5。裁剪宽度设为 0.2，比例怎么还能超过 1.2？把正优势和负优势放在一起看，你会发现 PPO 改变的是一条经验还能带来多少收益。

<a name="why"></a>

## 为什么需要一份旧策略

上一节里你采完一批回答，得到了每个有效动作的优势。长回答生成很慢，希望同一批数据能多用几次。但做完第一次更新后，这些动作来自更新前的模型，继续把它们当作当前模型抽出的样本，取平均的分布已经错了。

对固定的状态 $`s`$，记采样策略为 $`\pi_0`$，训练中不断变化的策略为 $`\pi_\theta`$。先假设 $`\pi_\theta`$ 要赋予正概率的动作都能被 $`\pi_0`$ 采到。给任意动作函数 $`f`$，在期望里同时乘除旧概率。在采样策略的支持集上，定义概率比

```math
r(a)=\frac{\pi_\theta(a\mid s)}{\pi_0(a\mid s)}.
```

把当前概率写成旧概率乘比值，求和时就能改用旧策略的样本。

```math
\begin{aligned}
&\sum_a\pi_\theta(a\mid s)f(a)\\[0pt]
&=\sum_{a:\pi_0(a\mid s)\gt{}0}\pi_0(a\mid s)\, r(a)f(a)\\[0pt]
&=\mathbb E_{a\sim\pi_0}[r(a)f(a)]
\end{aligned}
```

这叫重要性采样。分子分母都要针对**同一个状态、同一个已采动作**。动作概率是离散概率，把已抽到的动作固定，比例也就是两组参数对这次观测的似然比。它纠正了给定状态下的动作权重，还没有把整条轨迹走到这个状态的概率也换掉。

只能用旧策略有正概率的动作作分母。若新策略给旧策略从不选的动作分了概率，旧样本无法补出那部分期望。重加权这里先固定已看到的状态。

拿交卷例子计算。旧策略检查概率 0.6，新策略改成 0.75。检查的比值为 $`0.75/0.6=1.25`$，交卷的比值为 $`0.25/0.4=0.625`$。两类样本的比例按旧分布平均是 $`0.6\times1.25+0.4\times0.625=1`$。如果两个比值都用 1.25，就没有区分实际发生的动作。

例如旧策略对检查、交卷各给一半，新策略给 0.8 和 0.2，收益为 10 和 0。旧分布下重加权得 $`0.5\times1.6\times10=8`$，和新分布直接平均一致。

<a name="trpo"></a>

## 从真实改进量走到可计算的替代目标

考虑相同初始分布、有限回合且终态价值为零的情况。把旧策略的优势放到新策略实际走出的轨迹上。对下一步奖励与状态取条件期望后，优势相当于 $`R_{t+1}+\gamma V_0(S_{t+1})-V_0(S_t)`$。乘上 $`\gamma^t`$ 再沿时间加和，中间的旧价值前后抵消。

两步残差相加，$`(R_1+\gamma V_1-V_0)+\gamma(R_2+\gamma V_2-V_1)`$ 中两项 $`\gamma V_1`$ 抵消。终点价值为零时只剩新轨迹回报减旧起点价值。

```math
\begin{aligned}
&\mathbb E_{\tau\sim\pi_\theta}\sum_t \gamma^t A_0(S_t,A_t)\\[0pt]
&=\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_t\gamma^t R_{t+1}-V_0(S_0)\right]\\[0pt]
&=J(\pi_\theta)-J(\pi_0)
\end{aligned}
```

这一步仍需要新策略访问的状态。为了重复利用旧数据，改用旧策略的状态分布，再利用刚才的动作比值。把时间折扣合入状态权重，忽略与参数无关的共同常数，得到局部替代目标

沿新策略轨迹求期望才给出精确差值。用旧状态的访问频率替代后是局部近似，即使每个动作的比值都算对，访问了哪些状态仍可能变。

```math
L(\theta)=\mathbb E_{s,a\sim\pi_0}
\left[r_t(\theta)\hat A_t\right]
```

符号 $`s,a\sim\pi_0`$ 表示先从旧策略的访问分布拿到状态，再从旧策略抽动作。实践中也常直接对采到的有效时间步平均。状态访问变化越大，局部替代就越不可信。过大的比值还会让少数旧样本主导一批梯度。

信赖域策略优化（TRPO）尝试在这个目标之上约束新旧策略距离。常见的实践形式用旧状态下的平均 KL 散度作约束，$`\delta`$ 是允许的距离预算。

```math
\max_\theta L(\theta),\qquad
\mathbb E_{s\sim\pi_0}
D_{\rm KL}(\pi_0(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))\le\delta
```

为什么常提到二阶信息？在旧参数处两份分布重合，KL 值是零，一阶导数也为零。只做线性近似得不到有效的步长限制。令 $`x`$ 为参数增量，$`g`$ 为替代目标梯度，$`F`$ 为局部 KL 曲率矩阵。近似问题变成最大化 $`g^\top x`$ 并要求 $`x^\top Fx/2\le\delta`$。

在可微的内部最小点，KL 为零且一阶导为零。保留二阶项得到 $`\frac12\Delta^\top F\Delta`$，而收益先保留一阶项 $`g^\top\Delta`$。

若 $`F`$ 正定且 $`g\ne0`$，对 $`g^\top x-\lambda(x^\top Fx/2-\delta)`$ 求导，得到 $`g=\lambda Fx`$。把 $`x=F^{-1}g/\lambda`$ 代回边界，就得到

一维约束 $`fx^2/2\le\delta`$ 且 f 为正，故 $`|x|\le\sqrt{2\delta/f}`$。最大化 gx 时沿 g 的符号取边界。多维先解 $`Fu=g`$，再按二次约束缩放 u。

```math
x=\sqrt{\frac{2\delta}{g^\top F^{-1}g}}F^{-1}g
```

实际大模型不能轻易构造完整的参数平方矩阵。TRPO 采用矩阵向量乘积、迭代求解与线搜索等近似。理论改进界、平均 KL 约束和有限样本下实际更新有区别，不能承诺每一步测试得分都提高。

<a name="clip"></a>

## PPO-Clip 具体改变了哪一段

近端策略优化（PPO）有不同版本。这里只讨论最常见的裁剪版。它用一个方便一阶优化的保守替代目标。下面写的是要**最大化**的单样本收益，记 $`c(r)`$ 为把比值夹在 $`[1-\epsilon,1+\epsilon]`$ 之间的结果。

正优势取较小比值，低于下界仍用 r，高于上界才变平。负数相乘反转大小，所以负优势取较大比值，低于下界才变平。

```math
f(r,A)=\min\{rA,c(r)A\}
```

若 $`A\gt{}0`$，乘正数不改变大小。$`r`$ 在下界左边时原值更小，在上界右边时裁剪值更小。若 $`A\lt{}0`$，乘负数会翻转大小，原来取较小乘积等价于先取较大比值再乘负数。

```math
f(r,A)=
\begin{cases}
A\min(r,1+\epsilon),&A\gt{}0\\[0pt]
A\max(r,1-\epsilon),&A\lt{}0\\[0pt]
0,&A=0
\end{cases}
```

沿用开头的裁剪宽度 $`\epsilon=0.2`$，区间是 $`[0.8,1.2]`$。先看同一个比值 $`r=0.3/0.2=1.5`$。若优势为 2，比较 3 和 2.4，取 2.4。若优势为 $`-2`$，比较 $`-3`$ 和 $`-2.4`$，取更小的 $`-3`$。

| $`A`$ | $`r`$ | $`rA`$ | 裁剪后乘积 | 实际收益 | 对 $`r`$ 的斜率 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.5 | 3 | 2.4 | 2.4 | 0 |
| 2 | 0.5 | 1 | 1.6 | 1 | 2 |
| −2 | 1.5 | −3 | −2.4 | −3 | −2 |
| −2 | 0.5 | −1 | −1.6 | −1.6 | 0 |

把同一根竖线放在横轴 1.5 的位置。正优势图的点已经落在水平段，负优势图的点还在向下倾斜的线上。把竖线移到 0.5，再对照表中另两行。

<!-- book:widget:clip -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/ppo-1.png">
  <img src="../images/figures/ppo-1.png" width="100%" alt="图 8.1-1　同一概率比下正、负优势的两种斜率">
</picture>

**图 8.1-1　同一概率比下正、负优势的两种斜率。** 横轴 1.5 对应概率从 0.2 变到 0.3。优势为 2 时，收益停在 2.4。优势为 −2 时，收益仍降到 −3。两处的斜率分别为 0 和 −2，比值本身仍是 1.5。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#ppo/clip)
<!-- /book -->

把好动作的概率升得足够高，继续提高不再增加这一项收益。让好动作突然变得很少见，仍需要有信号把它拉回来。对差动作，两个方向正好反过来。上表折点以外的斜率可直接从分段式读出，折点本身要看自动微分选择的规则。

**PPO 没有把模型输出投影回区间。** 同一组参数同时影响许多词，另一个位置的梯度、熵项和价值头都可能继续推动概率变化。即使一个样本的策略项截平，整张网络也不会停止更新。

<a name="gradient"></a>

## 概率比和梯度怎样接起来

旧分数在采样时保存，记实际动作的新旧对数概率为 $`\ell,\ell_0`$。直接用差值还原比值，避免把两条很小的概率先各自算出来再相除。

```math
r=e^{\ell-\ell_0},\qquad
\frac{\partial r}{\partial\ell}=r
```

当选择了原乘积且不在折点时，$`\partial f/\partial\ell=rA`$。当选择了固定的裁剪乘积，导数为零。对一批大小为 $`N`$ 的动作，最小化损失时还要乘 $`-1/N`$。第一次更新前若所有 $`r=1`$，即使正负优势平均抵消，梯度也未必为零，因为各动作的 $`\nabla\ell`$ 不同。

$`r=e^{\ell-\ell_{old}}`$，故 $`\partial f/\partial\ell=(\partial f/\partial r)r`$。在线性段为 rA，平台为零。最小化负收益还要换符号。

<a name="code"></a>

## 用两种比例检查实现

<!-- book:code:ppo -->
<a name="code-ppo"></a>

[查看源文件 `ppo.py`](../../labs/solutions/ppo.py)

```python
"""8.1 PPO 的策略项。传入已经抽取出的实际动作对数概率。"""
import torch


def clipped_loss(logp, old, adv, valid, eps=.2):
    """四个 [B,T]，最后一个为布尔掩码。返回负目标、越界率、真正截平率。"""
    if not valid.any() or not 0 <= eps < 1:
        raise ValueError("检查有效动作或裁剪宽度")
    ratio = (logp[valid] - old.detach()[valid]).exp()
    a = adv.detach()[valid]
    bounded = ratio.clamp(1-eps, 1+eps)
    raw, limited = ratio * a, bounded * a
    loss = -torch.minimum(raw, limited).mean()
    outside = (ratio != bounded).double().mean()
    active = (raw > limited).double().mean()
    return loss, outside, active


def sampled_kl(logp, ref, valid):
    """同形 [B,T]，抽样自当前策略时估计 KL(current || ref)，仅返回监控量。"""
    if not valid.any():
        raise ValueError("没有可用样本")
    delta = (ref.detach()[valid] - logp.detach()[valid]).double()
    return (torch.expm1(delta) - delta).mean()
```

**预期输出 · 仅定义，不打印**

只有一个有效动作，概率比为 1.5，优势为 −1。按默认裁剪范围，clipped_loss 返回损失 1.5、越界率 1、实际截平率 0。
<!-- /book -->

代码假设已在词表轴上取出实际动作的分数。四张输入都是 $`[B,T]`$，用布尔掩码抽出 $`N`$ 个有效动作，避免先对补位极端值求指数。`old` 和 `adv` 当成常量。只对当前模型的 `logp` 反传。

两行三列的有效标记若为 `[[1,1,0],[1,0,1]]`，转成布尔型后索引会按行取出四个数，形状 `[4]`。先过滤再取指数，避免无效位的无穷值污染结果。

用上表四个样本再加 $`(r,A)=(1,2)`$。总收益 $`2.4+1-3-1.6+2=0.8`$，所以损失是 $`-0.16`$。其中四项比值越界，仅两项因为取较小收益而进入平坦段。这里报告越界率 $`4/5`$ 和实际截平率 $`2/5`$。不同训练库可能给两者使用相似的字段名，复盘曲线时要回到计算代码。

第二个函数只做监控。令 $`p`$ 是实际抽样的当前分布，$`q`$ 是参考分布，假设二者在同一支持集上都为正。对 $`a\sim p`$，令 $`u=q(a)/p(a)`$，则 $`\mathbb E_p[u]=1`$。所以

```math
k_3=u-1-\ln u,\qquad
\mathbb E_p[k_3]=D_{\rm KL}(p\Vert q)
```

因为 $`\ln u\le u-1`$，单个样本的 $`k_3`$ 也非负。代码用 `expm1(d)` 算 $`e^d-1`$，减轻 $`d`$ 接近零时的消减误差。若数据仍由旧策略抽取，更新多轮后直接对它求均值，已经不再严格估计新策略下的同一个 KL。估计量的数值无偏和把它当作可微惩罚时梯度是否无偏也是两回事。

若 p、q 在相同支持集上为正，$`\mathbb E_p[q/p]=\sum_i q_i=1`$。所以 $`\mathbb E_p[q/p-1-\ln(q/p)]=D_{KL}(p\Vert q)`$。换采样分布后不能直接沿用。

<a name="practice"></a>

## 从一项损失到一轮 PPO

一轮通常先生成数据并保存旧对数概率、奖励和旧价值。然后构造固定的 [GAE](gae.md) 与价值目标。把同一批数据拆成小批训练若干次，每次重新计算新对数概率。策略项、价值回归和鼓励探索的熵项可以组合，符号约定为最小化时常写 $`L=-\bar f+c_v L_V-c_h H`$。最后重新采样，刷新旧策略记录。

网页先按表实现裁剪。再写 `labs/unit/ppo.py`，运行 `python -m labs.check ppo`。尝试把旧对数概率误写为新概率的 `detach()`。每轮比值都刚好为 1，阻止更新走远的机制就失效了。测试要用故意不同的新旧值，并检查两种比例和梯度。

优化器做最小化。策略收益和探索熵希望变大，放负号。价值误差希望变小，放正号。先单看每一项再调系数。

`labs.gradients ppo` 对比值本身求导。它用 `-4 * loss` 还原四项收益之和，所以四个结果依次是 0、2、负 2、0，不用再乘 r。

令旧概率 0.4、新概率 0.2，先算 `exp(logp-old)` 得 0.5。有效且优势为负 2 时，未裁剪收益负 1，裁剪后负 1.6，取较小者。无效位不计入平均。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 优势为 −2，概率比 1.5，宽度 0.2。取较小值后单项收益是多少？**

- A. −2.4
- B. −3
- C. 3

<details>
<summary>核对答案与理由</summary>

**B**　两个乘积为 −3 和 −2.4。增大差动作的概率仍需受到惩罚。

</details>

**2. 每个比值都越界，是否每个策略样本的梯度都被截平？**

- A. 不一定，取决于优势与方向
- B. 是，越界即为零
- C. 只有旧策略梯度为零

<details>
<summary>核对答案与理由</summary>

**A**　正优势越过上界、负优势低于下界时才进入对应的平坦区。

</details>

**3. 为什么不能在每个小批更新时把当前概率复制一份当旧概率？**

- A. 会改变动作数
- B. 会改变回报定义
- C. 比值会始终为 1，丢掉相对采样策略的变化

<details>
<summary>核对答案与理由</summary>

**C**　旧对数概率应该对应生成这批数据时的策略并保持固定。

</details>
<!-- /book -->

用 `python -m labs.gradients ppo` [复算表格中的四个斜率](../guide/setup.md#gradients)。检查程序先把最小化的平均损失乘以 $`-4`$，恢复为四项收益之和。忘掉这一步时，符号和倍数都会不一致。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-ppo"></a>

#### 逐项裁剪再取平均

ratio 是当前概率除旧概率的列表，adv 是对应的优势，eps 为裁剪宽度。逐项比较原收益和裁剪收益，返回平均收益的相反数。注意负优势。

- ratio · 每一步新旧动作概率比，非负
- adv · 同长的优势列表
- eps · 裁剪宽度，0 到 1，不含 1

逐项取较小收益后，返回负的均值。

```python
def solve(ratio, adv, eps):
    # 分别计算原比值和裁剪比值。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#ppo/ide/ppo)

**同一比值，两种符号**

输入　`[[1.5,1.5],[2,-2],0.2]`

输出　`0.3`

分别计算原比值和裁剪比值。

<details>
<summary>逐步提示</summary>

1. 分别计算原比值和裁剪比值。
2. 先各自乘优势，再取较小者。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**同一比值，两种符号**

```json
{"input":[[1.5,1.5],[2,-2],0.2],"expected":0.3}
```

分别计算原比值和裁剪比值。

**负优势低端**

```json
{"input":[[0.5],[-2],0.2],"expected":1.6}
```

先各自乘优势，再取较小者。

**五个典型区域**

```json
{"input":[[1.5,0.5,0.5,1.5,1],[2,2,-2,-2,2],0.2],"expected":-0.16}
```

先各自乘优势，再取较小者。

**负优势且上侧越界**

```json
{"input":[[1.8],[-1],0.1],"expected":1.8}
```

让差动作更常见时应继续惩罚。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(ratio, adv, eps):
    total = 0
    for r,a in zip(ratio,adv):
        clipped = max(1-eps,min(1+eps,r))
        total += min(r*a,clipped*a)
    return -total/len(adv)
```

</details>

**完整手写任务**　补全 [labs/unit/ppo.py](../../labs/unit/ppo.py)，从 仓库或练习包根目录运行 `python -m labs.check ppo`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [TRPO 原论文](https://arxiv.org/abs/1502.05477) 用于策略改进关系、状态分布替代及实际约束求解。
- [PPO 原论文，第 3 节](https://arxiv.org/abs/1707.06347) 与 [Spinning Up 的 PPO 说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 用于裁剪目标、分段解释与 KL 监控。
- [DeepSeekMath，第 4 节](https://arxiv.org/abs/2402.03300) 使用了上面的非负 KL 样本形式。训练中的采样条件见 [GRPO](grpo.md)。

<!-- book:footer -->
---

← 上一节 [7.5 Actor-Critic 与 GAE](gae.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.2 奖励模型与 RLHF](rlhf.md) →
<!-- /book -->

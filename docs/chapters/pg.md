# 7.4　策略梯度与 REINFORCE

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 7 章　强化学习基础](../../README.md#chapter-7)　·　[代码](#code-pg)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#pg)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#pg/ide)

建议先读　[7.1 MDP 与折扣回报](mdp.md)　·　[1.3 Softmax 与交叉熵](softmax.md)

<details>
<summary>本节目录</summary>

- [01　先不用抽样，直接求出正确答案](#exact)
- [02　把概率的导数变成平均](#score)
- [03　不能把未来当常数时，改从整条轨迹推导](#trajectory)
- [04　为什么只用从当步起的回报](#causality)
- [05　基线怎样减小波动](#baseline)
- [06　把上升方向交给最小化优化器](#code)
- [07　静默错误与验收](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

假设检查后通过能得高分，可「检查」是从两个选项里随机抽出来的。抽样操作不能像矩阵乘法那样直接求导，模型为什么还能学会更常检查？我们先在一个能把答案全部列完的问题上求真梯度，再把它改写成只需采一条路径的估计。

<a name="exact"></a>

## 先不用抽样，直接求出正确答案

沿用前面的交卷问题，折扣 0.9。将检查后可能发生的两种情况先平均，得到 $`Q(S,\text{check})=1.3`$，直接提交为 1。后面没有其他可学习的决定。用一个实数分数 $`z`$ 控制检查概率，$`p=\sigma(z)`$，直接提交的概率为 $`1-p`$。

```math
J(z)=(1-p)\times1+p\times1.3=1+0.3p
```

$`J`$ 是从起点出发的期望回报，目标是增大它。对 $`z`$ 求导，已知 Sigmoid 的导数是 $`p(1-p)`$。

```math
\frac{dJ}{dz}=0.3p(1-p)
```

当 $`p=0.6`$，导数是 $`0.3\times0.6\times0.4=0.072`$。这给了我们一个很好的裁判。无论后面把式子改写成什么样，抽样估计的平均都应该等于 0.072。

下面先把 0.072 改写成“抽到交卷怎么算、抽到检查怎么算”，再看一次只抽一个动作时，估计值会怎样波动。

<a name="score"></a>

## 把概率的导数变成平均

令每个动作得到的平均收益为 $`q(a)`$。先考虑一步问题，$`q(a)`$ 不直接依赖参数。有限动作集合下，期望可以写成加权和。对正概率使用对数的导数。

```math
\nabla_\theta\log \pi_\theta(a)
=\frac{\nabla_\theta\pi_\theta(a)}{\pi_\theta(a)}
```

把右边的分母乘回去。这样就能把每一项凑成「出现概率 × 这个动作的贡献」。

```math
\begin{aligned}
\nabla J&=\sum_a q(a)\nabla\pi_\theta(a)\\[0pt]
&=\sum_a\pi_\theta(a)\,q(a)\nabla\log\pi_\theta(a)\\[0pt]
&=\mathbb E_{a\sim\pi_\theta}[q(a)\nabla\log\pi_\theta(a)]
\end{aligned}
```

为什么这样改写有用？第一行要求把所有动作的结果都准备好，最后一行可以按当前策略采样。固定采到的动作，只对这个动作的**对数概率**求导，再乘它带来的收益。这里没有对抽签的结果求导。

回到二元选择。检查的对数概率导数为 $`p(1-p)/p=1-p`$，交卷的导数为 $`-p(1-p)/(1-p)=-p`$。当 $`p=0.6`$，抽到检查取 $`1.3\times0.4=0.52`$，抽到交卷取 $`1\times(-0.6)=-0.6`$。两项平均为

固定单步动作收益 q，$`J=\sum_a\pi_\theta(a)q(a)`$。由 $`\nabla\ln\pi=\nabla\pi/\pi`$，可把 $`\nabla\pi`$ 改写为 $`\pi\nabla\ln\pi`$，于是能按策略抽样估计和式。

```math
0.6\times0.52+0.4\times(-0.6)=0.072
```

单次样本可能给出负方向，长期平均仍指向真实梯度。若把策略里概率已被强制设为零的动作拿来计算对数，会越过这个推导的适用范围。尤其要注意采样时是否用了截断候选集。

<a name="trajectory"></a>

## 不能把未来当常数时，改从整条轨迹推导

在多步问题里，某动作后能得到的收益还取决于后续策略。若直接把上一段里的 $`q(a)`$ 换成多步价值又假装它固定，就漏掉了策略对未来选择的影响。改为对完整轨迹取期望。

令 $`R(\tau)=\sum_{k=0}^{T-1}\gamma^kR_{k+1}`$。假设初始分布、环境转移和奖励规则没有可直接求导的策略参数依赖，且允许交换求导与期望。与 [轨迹分解](mdp.md#trajectory) 对照，取对数会把连乘变成多项相加。

轨迹总收益就是起点回报 $`G_0`$。得分函数是轨迹对数概率对参数的梯度。初态和环境转移若不含策略参数，求导后只留下每步的动作对数概率。

先把策略不直接控制的两项写成 $`C(\tau)`$。

```math
\begin{aligned}
&C(\tau)=\log\rho(s_0)\\[0pt]
&\quad+\sum_t\log P(s_{t+1},r_{t+1}\mid s_t,a_t)
\end{aligned}
```

剩下每个时刻选择动作的对数概率，累加起来就是参数直接出现的部分。

```math
\log p_\theta(\tau)=C(\tau)+\sum_t\log\pi_\theta(a_t\mid s_t)
```

固定这条已经发生的轨迹再求导，初始与环境那两部分对参数的导数为零。轨迹分布仍然会随参数改变，这个影响由各时刻的策略得分捕获。

```math
\nabla J=\mathbb E_{\tau\sim\pi_\theta}
\left[R(\tau)\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\right]
```

这里区分两种视角。问哪条轨迹会被抽到时看概率。把已采到的轨迹固定，沿参数方向比较它多容易出现时看似然。若奖励函数本身显式包含当前模型的可微量，还会有额外求导问题，不能无条件照搬这个式子。

<a name="causality"></a>

## 为什么只用从当步起的回报

设 $`H_t`$ 是做第 $`t`$ 次决定前已经知道的历史。记 $`g_t=\nabla\log\pi_\theta(A_t\mid S_t)`$，它是与参数同形的向量。按当前策略对所有动作求平均，对数概率的梯度均值等于零。

```math
\begin{aligned}
\mathbb E[g_t\mid H_t]
&=\sum_a\nabla\pi_\theta(a\mid S_t)\\[0pt]
&=\nabla\sum_a\pi_\theta(a\mid S_t)\\[0pt]
&=\nabla 1=0
\end{aligned}
```

在同一段历史下，已经发生的奖励不会因这次选了哪个动作而改变。将任何一个已知的过去奖励乘到上式左边，条件均值仍为零。于是可以从第 $`t`$ 项的权重里消掉所有过去的奖励，保留

给定动作前的历史，过去奖励已确定。此时 $`\sum_a\pi(a)\nabla\ln\pi(a)=\sum_a\nabla\pi(a)=\nabla1=0`$，乘任何已知的过去奖励仍为零。

```math
\sum_{k=t}^{T-1}\gamma^k R_{k+1}
=\gamma^t\sum_{j=0}^{T-t-1}\gamma^j R_{t+j+1}
=\gamma^tG_t
```

得到本节的有限时域、从初始状态计折扣的版本。

```math
\boxed{\nabla J=\mathbb E\left[\sum_t\gamma^t G_t\,g_t\right]}
```

有些实现不写外面的 $`\gamma^t`$。有些直接取 $`\gamma=1`$，有些已经把折扣放到状态采样分布中，还有些采用不同的近似目标。比较实现时先看从什么目标出发和怎样抽时间步。本页网页题明确用起点折扣，不在时间轴上再求平均。

<a name="baseline"></a>

## 基线怎样减小波动

把任何给定状态下与当前抽到哪个动作无关的量 $`b(s)`$ 乘上得分梯度，按动作取期望也为零。因此可以将 $`G_t`$ 换成 $`G_t-b(S_t)`$。这里把基线作为本次更新的固定权重。它可以由另一个网络预测，但策略损失不应沿这条权重路径反传。

固定状态后 $`b(s)`$ 可以提出动作求和号，剩下的得分函数期望为零。若基线偷偷看了这一步选的动作，就不能这样提出。

把检查后的随机结果先取平均，交卷和检查的动作价值 $`q`$ 分别为 1 和 1.3。只保留抽动作的随机性。取基线 $`b=V(S)=1.18`$，从每个动作的价值里减去同一个数。

| 动作 | 概率 | $`q-b`$ | 对数概率对 $`z`$ 的导数 | 单次估计 |
|---|---:|---:|---:|---:|
| 交卷 | 0.4 | −0.18 | −0.6 | 0.108 |
| 检查 | 0.6 | 0.12 | 0.4 | 0.048 |

横着读检查这一行。检查比基线高 $`1.3-1.18=0.12`$，对数概率的导数是 $`1-0.6=0.4`$，两数相乘得到 0.048。换成交卷，两个因子都是负数，乘积也是正的。这里求的是让期望回报增大的方向。

<!-- book:widget:bandit -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/pg-1.png">
  <img src="../images/figures/pg-1.png" width="100%" alt="图 7.4-1　减去状态基线后的两种单次估计">
</picture>

**图 7.4-1　减去状态基线后的两种单次估计。** 取基线 1.18 时，交卷给出 (1 − 1.18) × (−0.6) = 0.108，检查给出 (1.3 − 1.18) × 0.4 = 0.048。再按 0.4 和 0.6 加权，期望梯度为 0.072。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#pg/baseline)
<!-- /book -->

把检查概率固定在 0.6，只改基线。先调到 0，再调到 1.18。每行最后一个数会变，再按动作概率求平均时，改变的部分恰好抵消。实际采样还会抽到不同的检查结果，因此多一层波动。

均值仍为 $`0.4\times0.108+0.6\times0.048=0.072`$。方差从无基线时的 $`0.301056`$ 降到了 $`0.000864`$。你甚至可以把基线调到 1.12，让两种动作的估计都等于 0.072。**状态价值是常用基线，不保证在每个例子中都把梯度方差降到最低。**

为什么 1.12 恰好奏效？只要求 $`(1-b)(-0.6)=(1.3-b)0.4`$，移项得到 $`b=1.12`$。若重复实验时还要抽到通过或出错，两种检查结果的回报不同，不可能只靠一个常数消除全部波动。

<a name="code"></a>

## 把上升方向交给最小化优化器

把一批轨迹排成 $`[B,T,A]`$ 的未归一化分数，动作编号、回报与基线都是 $`[B,T]`$。每行是一条同长度轨迹，$`A`$ 是动作数。先沿动作轴取 `log_softmax`，再用每个时间步真实抽到的编号取值。

```math
L_{\rm PG}=-\frac1B\sum_{i,t}\gamma^t
{\mathrm{sg}}(G_{it}-b_{it})\log\pi_\theta(a_{it}\mid s_{it})
```

$`{\mathrm{sg}}`$ 表示数值照用，但不沿这个量求导。负号把要最大化的方向换成优化器默认的下降方向。这个标量是让自动微分给出所需梯度的替代损失，数值本身不等于负回报。

<!-- book:code:pg -->
<a name="code-pg"></a>

[查看源文件 `pg.py`](../../labs/solutions/pg.py)

```python
"""7.4 单条或多条同长度轨迹，批平均、时间求和。"""
import torch


def reinforce(logits, actions, returns, baseline, gamma):
    """logits[B,T,A]，其他张量均为 [B,T]。返回有外层折扣的最小化目标，优势停止梯度。"""
    logp = logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    time = torch.arange(logp.size(1), device=logp.device)
    discount = logits.new_tensor(gamma).pow(time)
    adv = (returns - baseline).detach()
    return -(discount * logp * adv).sum(-1).mean()


def exact_bandit(logits, rewards):
    """单状态单次决策，枚举所有动作。输入两个 [A] 向量，返回期望奖励及其对分数的解析梯度。"""
    p = logits.softmax(0)
    mean = (p * rewards).sum()
    return mean, p * (rewards - mean)
```

**预期输出 · 仅定义，不打印**

两个动作的分数相同，奖励分别是 0 和 2。exact_bandit 返回期望奖励 1 和分数梯度 [−0.5,0.5]，提高第二个动作的分数能增大期望奖励。
<!-- /book -->

`actions[..., None]` 增加长度 1 的动作轴，用 `gather` 取出一项后去掉它。时间权重是 $`[T]`$，广播到每条轨迹。最后一步先沿时间求和，再对轨迹平均。变长轨迹应另传有效动作掩码，不让补位成为一个真实行动。

最小化 $`-\sum_i A_i\ln\pi_\theta(a_i\mid s_i)/B`$ 时，固定优势，梯度为 $`-\sum_i A_i\nabla\ln\pi_\theta/B`$。若不切断优势分支，还会多出对优势本身求导的一项。

如果动作是连续的，策略可以输出高斯分布的均值与标准差。此时对数项对应观测动作处的对数密度，单点概率为零。相同的得分函数方法在相应正则条件下仍可用，代码还要沿动作分量汇总联合对数密度。

对动作 j 的分数求导，$`\sum_i q_i p_i(\delta_{ij}-p_j)=q_jp_j-p_j\sum_i q_ip_i=p_j(q_j-J)`$。动作收益超过平均时，提高它的分数会增大目标。

<a name="practice"></a>

## 静默错误与验收

常见错法是用 `argmax` 选动作再声称按原策略抽样，或用旧模型多轮产生的数据直接套同策略公式。两者改变了取期望的分布。另一个错误是让基线梯度从策略损失流回价值网络。检查时给回报和基线都打开梯度，单独反传策略损失，它们不该收到这一项的梯度。

网页题手写 REINFORCE。再补 `labs/unit/pg.py`，运行 `python -m labs.check pg`。先让两动作的精确导数与自动微分一致，再解释多动作时为什么第 $`i`$ 个分数的导数是 $`p_i(q_i-\sum_jp_jq_j)`$。这恰好复用了 [Softmax 的非对角项](softmax.md)。

两动作等概率，收益为 1、3，平均为 2。两个动作分数的导数为负 0.5 和正 0.5，和为零。若写的是待最小化损失，两个符号都反过来。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 检查概率 0.6，检查收益均值 1.3，交卷 1。对检查分数 z 的真梯度是多少？**

- A. 0.3
- B. 0.072
- C. 1.18

<details>
<summary>核对答案与理由</summary>

**B**　收益差 0.3 再乘 Sigmoid 导数 0.6×0.4。1.18 是期望回报。

</details>

**2. 在相同状态下可以无条件减去哪一项而保持得分估计的期望？**

- A. 只看状态的固定基线
- B. 当前动作自己的真实回报
- C. 只在动作成功时减 1

<details>
<summary>核对答案与理由</summary>

**A**　对当前动作取平均，得分函数的期望为零。依赖所选动作的减项未必满足这个等式。

</details>

**3. 替代损失变小，能直接推出环境平均回报上升吗？**

- A. 只要同批量就可以
- B. 只要设了基线就可以
- C. 不能，需重新采样评估

<details>
<summary>核对答案与理由</summary>

**C**　替代损失在给定样本上提供梯度方向，策略改变后连样本分布也会变化。

</details>
<!-- /book -->

运行 `python -m labs.gradients pg` 可[核对两个动作的梯度](../guide/setup.md#gradients)。两个分数一起加一时概率不变，这对两个动作分数的导数之和有什么要求？

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-pg"></a>

#### REINFORCE 替代损失

p 是每步实际选中动作的概率列表，均为正。returns 是从当步算起的回报，baseline 是各步基线。乘上从 0 次幂开始的外层折扣，按时间求和，返回最小化用的损失。

- p · 每次实际动作的正概率，至多 1
- returns · 从各步开始的回报
- baseline · 对应各步的基线
- gamma · 外层折扣

返回批量为一时的标量替代损失。

```python
import math

def solve(p, returns, baseline, gamma):
    # 取自然对数后乘以回报与基线之差。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#pg/ide/pg)

**时间折扣**

输入　`[[0.5,0.5],[3,1],[2,2],0.5]`

输出　`0.34657359`

取自然对数后乘以回报与基线之差。

<details>
<summary>逐步提示</summary>

1. 取自然对数后乘以回报与基线之差。
2. 折扣从 0 次方开始，整体取负。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**时间折扣**

```json
{"input":[[0.5,0.5],[3,1],[2,2],0.5],"expected":0.34657359}
```

取自然对数后乘以回报与基线之差。

**负优势**

```json
{"input":[[0.25],[0],[1],1],"expected":-1.38629436}
```

折扣从 0 次方开始，整体取负。

**完全抵消**

```json
{"input":[[0.2,0.1],[1,2],[1,2],0.9],"expected":0}
```

折扣从 0 次方开始，整体取负。

**零折扣**

```json
{"input":[[0.5,0.1],[1,2],[0,0],0],"expected":0.6931471805599453}
```

时间零位置的外层权重是 1。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(p, returns, baseline, gamma):
    return -sum(gamma**i*(g-b)*math.log(x)
                for i,(x,g,b) in enumerate(zip(p,returns,baseline)))
```

</details>

**完整手写任务**　补全 [labs/unit/pg.py](../../labs/unit/pg.py)，从 仓库或练习包根目录运行 `python -m labs.check pg`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [David Silver，策略梯度](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-7-policy-gradient-methods.pdf) 用于从一步选择走到多步控制。
- [Spinning Up，策略优化的推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) 用于轨迹对数概率、因果性与基线。这里额外保留了起点折扣的外层幂。
- [Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于核对采样、策略更新与独立价值回归的顺序。

<!-- book:footer -->
---

← 上一节 [7.3 从 MC、TD 到 DQN](td.md)　·　[全书目录](../../README.md#contents)　·　下一节 [7.5 Actor-Critic 与 GAE](gae.md) →
<!-- /book -->

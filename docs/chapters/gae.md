# 7.5　Actor-Critic 与广义优势估计

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 7 章　强化学习基础](../../README.md#chapter-7)　·　[代码](#code-gae)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#gae)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#gae/ide)

建议先读　[7.4 策略梯度](pg.md)　·　[7.3 从 MC、TD 到 DQN](td.md)

<details>
<summary>本节目录</summary>

- [01　给同一个状态的两个动作一个共同参照](#advantage)
- [02　一步误差为什么可以估计优势](#delta)
- [03　两步、三步，再到任意步](#telescope)
- [04　两个掩码分别管什么](#boundary)
- [05　训练演员与评论家](#code)
- [06　动手验收](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

你花半分做检查，最后通过了。这次选择到底好在第一步，还是只是碰巧遇上好结果？策略网络负责做决定，价值网络给出「走到这里通常能得多少分」。广义优势估计把近处和远处的偏差按比例合起来，为每一步提供一个可训练的信号。

<a name="advantage"></a>

## 给同一个状态的两个动作一个共同参照

估计第 t 步状态价值时，只能用选动作前已经知道的前缀。若隐藏状态中已塞进本步答案，基线会依赖当前动作，前节的抵消证明便失效。

演员（Actor）输出策略 $`\pi_\theta(a\mid s)`$，评论家（Critic）用 $`V_\phi(s)`$ 估计当前策略接下来的平均回报。二者可以各用一个网络，也可以共享部分层，最后接不同输出头。以离散动作为例，输入一批前缀的表示 $`H`$。

| 张量 | 形状 | 预测什么 |
|---|---|---|
| $`H`$ | $`B\times T\times D`$ | 每次行动前的信息 |
| 策略权重 | $`D\times A`$ | 右乘后得到 $`B\times T\times A`$ 个分数 |
| 价值权重 | $`D\times1`$ | 右乘后挤掉末轴，得到 $`B\times T`$ 个标量 |

策略头最后一轴做 Softmax，输出动作概率。价值头要表达的回报可以为负，也可能大于 1，不应该在时间轴上做概率归一化。若 $`H`$ 的每一行已经读到了本次要预测的动作，价值基线就可能偷看答案。因果模型里记得与 [标签移位](sft.md#align) 一起核对位置。

给一个动作的平均表现减去该状态下的通常水平，得到优势函数。

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
```

交卷问题中，起点通常为 1.18。检查优势 $`1.3-1.18=0.12`$，直接交卷优势 $`1-1.18=-0.18`$。按策略加权后 $`0.6\times0.12+0.4\times(-0.18)=0`$。这是理论优势的性质。有限样本和估得不准的价值网络都可能让样本均值偏离零。

<a name="delta"></a>

## 一步误差为什么可以估计优势

先假设手中有完全正确的 $`V^\pi`$。当状态、动作给定，下一步仍有随机性。定义

```math
\delta_t=R_{t+1}+\gamma V^\pi(S_{t+1})-V^\pi(S_t)
```

把终点价值设为 0。前两项在给定 $`(s,a)`$ 下的期望恰好是 [Bellman 方程](bellman.md#derive) 里的动作价值。最后一项已经确定，可以直接提出期望。

```math
\mathbb E[\delta_t\mid s,a]=Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a)
```

回到具体数字，检查后通过时误差为 $`-0.5+0.9\times3-1.18=1.02`$，出错时为 $`-0.5+0.9\times(-1)-1.18=-2.58`$。按条件概率平均 $`0.75\times1.02-0.25\times2.58=0.12`$。一次顺利的经历会给出远大于真实优势的估计。

实际只有近似的 $`V_\phi`$。若它在后继状态上长期估高，一步误差会把这个乐观偏差传给当前动作。能否多看几次真实奖励，减少对下一步价值的依赖？

<a name="telescope"></a>

## 两步、三步，再到任意步

暂时省略下标 $`\phi`$，令 $`V_t`$ 表示行动前的估计。展开两个相邻的 TD 残差。

```math
\begin{aligned}
&\delta_t+\gamma\delta_{t+1}\\[0pt]
&=r_{t+1}+\gamma V_{t+1}-V_t\\[0pt]
&\quad+\gamma(r_{t+2}+\gamma V_{t+2}-V_{t+1})\\[0pt]
&=r_{t+1}+\gamma r_{t+2}+\gamma^2 V_{t+2}-V_t
\end{aligned}
```

中间估计 $`V_{t+1}`$ 一正一负正好消去。每多加一项，就再消去一个中间价值。累计 $`n`$ 项得到一个用 $`n`$ 次真实奖励、再借用一次尾部估计的优势。

```math
\hat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l+1}+\gamma^n V_{t+n}-V_t
```

看得更远会减少中间的自举，但更多随机奖励也进入了估计。广义优势估计（Generalized Advantage Estimation，GAE）把不同长度的估计加权。为了看清尾项，先只剩三步。给一步、两步、三步的权重依次为 $`1-\lambda,(1-\lambda)\lambda,\lambda^2`$，三项和为 1。

三步时权重为 $`1-\lambda,(1-\lambda)\lambda,\lambda^2`$，尾项吃掉剩余质量。依次加权 $`\delta_0`$、$`\delta_0+\gamma\delta_1`$、$`\delta_0+\gamma\delta_1+\gamma^2\delta_2`$，合并后系数是 $`1,\gamma\lambda,(\gamma\lambda)^2`$。

- 第一个残差在三种长度中都有，所以系数为 1。
- 第二个残差只出现在后两种，系数为 $`\gamma[(1-\lambda)\lambda+\lambda^2]=\gamma\lambda`$。
- 第三个只在最后一种，系数为 $`\gamma^2\lambda^2`$。

一般形式就变成一串逐项衰减的残差，拆出第一项可以线性时间倒序计算。

```math
\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l},\qquad
\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}
```

当 $`\lambda=0`$，只看一步残差。$`\lambda=1`$ 且直到真实终点时，所有中间估计都消去，只剩完整回报减去当前价值。若轨迹在中间截断，最后还会保留一个续值估计。

<a name="boundary"></a>

## 两个掩码分别管什么

现在拿到的检查后通过轨迹为 $`[-0.5,3]`$，评论家暂时估计 $`V(S)=1,V(B)=2`$，终点价值 0。取 $`\gamma=0.9,\lambda=0.5`$。末步残差是 1，第一步是 0.3，往前传递后得到 $`\hat A_0=0.3+0.45\times1=0.75`$。

先看左格。评论家原来估计起点能得 1 分，现在花去 0.5，后继估计折回今天值 $`0.9\times2=1.8`$，所以本步比预想多 $`-0.5+1.8-1=0.3`$。中间格再补一项。实际提交得 3，后继却只估了 2，多出的 1 经 $`\gamma\lambda=0.45`$ 折回，补上 0.45。

<!-- book:widget:gae -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/gae-1.png">
  <img src="../images/figures/gae-1.png" width="100%" alt="图 7.5-1　当前残差和下一步优势怎样合并">
</picture>

**图 7.5-1　当前残差和下一步优势怎样合并。** 本步残差是 0.3。把下一步优势 1 乘以折扣 0.9 和系数 0.5，得到 0.45。两项相加为 0.75，前提是可以沿同一条轨迹继续递推。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#gae/boundary)
<!-- /book -->

切到「外部截断」。你只采到检查这一步，已经看到了重置前的后继观测 $`B`$，但没有继续提交。此时还能用 $`V(B)=2`$，不能从下一局偷取后续奖励。再切到「真正终止」，想象规则变成检查后就立即结束，本步只收到 $`-0.5`$，不再有后继价值。外部截断时优势为 0.3，真正终止时优势为 $`-0.5-1=-1.5`$。这两种情况下，调节 $`\lambda`$ 都没有后一步可以传回。

| 本步之后发生什么 | 下一状态价值是否保留 | 下一条记录的残差能否接上 |
|---|---|---|
| 同一回合继续 | 是 | 是 |
| 到达真正终点 | 否 | 否 |
| 采样提前截断并重置 | 用重置前的末观测估值 | 否 |

令 $`d_t`$ 表示真正终止，$`c_t`$ 表示需要切断后续递推。真正终止也要切断。把后继估计单独作为一张表传入很重要。自动重置环境里，下一条记录的起点可能已经换题了。

检查后到 B 时被外部截断。假设估值器给 B 打 2 分，当前目标仍用 $`-0.5+0.9\times2=1.3`$。下一格若已重置为新题，不能把新题优势接进来。

```math
\delta_t=r_{t+1}+\gamma(1-d_t)V_{t+1}^{\rm final}-V_t
```

```math
\boxed{\hat A_t=\delta_t+\gamma\lambda(1-c_t)\hat A_{t+1}}
```

任务定义本来就包含的有限时间预算可以构成真正终止，此时状态要带上剩余时间。人为限制采样段长度则常常只是外部截断。对语言模型的最大生成长度也要先看任务规则。若规定超长即失败并结束，和为了分段计算暂时停下，目标不同。

<a name="code"></a>

## 训练演员与评论家

<!-- book:code:gae -->
<a name="code-gae"></a>

[查看源文件 `gae.py`](../../labs/solutions/gae.py)

```python
"""7.5 两种边界。next_v 是重置前的后继观测对应的价值。"""
import torch


@torch.no_grad()
def advantages(r, v, next_v, terminated, truncated, gamma, lam):
    """输入除最后两个系数外均为 [B,T]。返回未标准化优势与价值回归目标。"""
    delta = r + gamma * next_v.masked_fill(terminated, 0.) - v
    cut = terminated | truncated
    out = torch.zeros_like(delta)
    carry = torch.zeros_like(r[:, 0])
    for t in reversed(range(r.size(1))):
        carry = delta[:, t] + gamma * lam * carry.masked_fill(cut[:, t], 0.)
        out[:, t] = carry
    return out, out + v
```

**预期输出 · 仅定义，不打印**

最后一步真正终止，奖励为 3，当前价值估计为 2。advantages 在这一步返回的优势为 1，价值回归目标为 3。
<!-- /book -->

`r, v, next_v` 都是 $`[B,T]`$，每个时间位置存一个标量。`masked_fill(terminated, 0.)` 先决定续值是否有效，再用 `cut` 处理后续残差。整段放在 `no_grad` 下，返回的都是本轮训练要使用的固定目标。例子没有填充，变长批次还要在有效尾部切断，并在最终归约时排除补位。

`@torch.no_grad()` 只在该函数的计算范围内停止记录求导图。两个布尔张量用 `|` 逐项取或，`~` 取反，分别构造是否接续估值和是否接续优势的开关。

给定旧价值 $`V^{\rm old}`$ 和刚才算出的原始优势，构造回归目标 $`\hat R=\hat A+V^{\rm old}`$。第一步目标是 $`0.75+1=1.75`$。新评论家可最小化

优势里有 $`-V_t^{old}`$，加回旧估值就抵消了这一项。若只有一步，回归目标正好是 $`r+\gamma V_{t+1}^{old}`$，真正终止时只剩 r。

```math
L_V=\frac{1}{2N}\sum_i(V_\phi(s_i)-\hat R_i)^2
```

这里 $`N`$ 是有效行动数。演员使用的是优势，在 [策略损失](pg.md#code) 中替代 $`G-b`$。一些实现会为了控制更新幅度标准化演员侧的优势。请先用原始优势做好价值目标，再单独标准化。否则评论家学到的数值尺度会随批次漂移。

先取 `adv, ret = advantages(...)`。演员最小化 `-(logp * adv).mean()`，评论家最小化 `(value-ret).square().mean()`。合并损失前检查两者使用同一批有效位置，旧估值应保持固定。

<a name="practice"></a>

## 动手验收

网页已给出残差，先只写倒序部分。再补 `labs/unit/gae.py`，运行 `python -m labs.check gae`。把两局拼起来，第二局第一步奖励改成一百万，第一局尾部的优势不得受到影响。再把截断前的后继价值从 2 改为 3，第一步的截断目标应增加 0.9。

下一章会用这些已经算好的优势，解决同一批经历反复训练时，新策略与采样策略偏离的问题。

两步奖励均为 1，旧值与后继估值都为 2，折扣 0.5、λ 为 1。若第二步真终止，第二步优势为负 1。首步正常继续得负 0.5，首步截断得 0，首步真终止得负 1。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 残差为 [0.3,1]，折扣 0.9，λ 为 0.5，中间连续。起点优势？**

- A. 0.75
- B. 1.2
- C. 0.3

<details>
<summary>核对答案与理由</summary>

**A**　第二个残差乘 0.9×0.5，得到 0.45，再加 0.3。

</details>

**2. 外部截断后环境立即重置，如何处理？**

- A. 丢弃后继价值，连接下一局
- B. 用末观测估值，切断后续递推
- C. 用重置后的新起点估值

<details>
<summary>核对答案与理由</summary>

**B**　原任务没有结束，因此保留重置前的状态价值，但下一条记录可能已经属于另一局。

</details>

**3. 评论家的目标该用哪一种优势？**

- A. 演员标准化后的优势
- B. 只看正的优势
- C. 未标准化优势加旧价值

<details>
<summary>核对答案与理由</summary>

**C**　要保留奖励与价值的原尺度。按批标准化后的优势不能直接作为回归目标的增量。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-gae"></a>

#### 倒序递推优势

delta 已给出每一步的时序差分误差，cut 中的 1 表示此步结束后切断递推。gamma 和 lam 分别为折扣与 GAE 系数。按正序返回所有未标准化优势。

- delta · 每步的 TD 残差
- cut · 每步结束时是否停止向后跨越，0 或 1
- gamma · 折扣
- lam · GAE 系数

与输入等长的优势列表。

```python
def solve(delta, cut, gamma, lam):
    # 从最后一个残差向前递推。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#gae/ide/gae)

**部分保留后续**

输入　`[[0.9,-0.1,1],[0,0,1],0.9,0.5]`

输出　`[1.0575,0.35,1]`

从最后一个残差向前递推。

<details>
<summary>逐步提示</summary>

1. 从最后一个残差向前递推。
2. cut 为 1 时只保留自己的残差。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**部分保留后续**

```json
{"input":[[0.9,-0.1,1],[0,0,1],0.9,0.5],"expected":[1.0575,0.35,1]}
```

从最后一个残差向前递推。

**两次结束**

```json
{"input":[[1,2,3],[1,0,1],1,1],"expected":[1,5,3]}
```

cut 为 1 时只保留自己的残差。

**仅一步残差**

```json
{"input":[[1,-2],[0,1],0.9,0],"expected":[1,-2]}
```

cut 为 1 时只保留自己的残差。

**检查后答对**

```json
{"input":[[0.3,1],[0,1],0.9,0.5],"expected":[0.75,1]}
```

残差的传递系数是 0.45。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(delta, cut, gamma, lam):
    a, out = 0, []
    for i in range(len(delta)-1,-1,-1):
        a = delta[i]+gamma*lam*(1-cut[i])*a
        out.append(a)
    return out[::-1]
```

</details>

**完整手写任务**　补全 [labs/unit/gae.py](../../labs/unit/gae.py)，从 仓库或练习包根目录运行 `python -m labs.check gae`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [GAE 原论文，第 3 节](https://arxiv.org/abs/1506.02438) 用于多步残差、加权展开以及偏差与方差的讨论。
- [Gymnasium 时间边界指南](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 用于区分终止与外部截断。这里给出两个独立掩码和重置前的价值输入。
- [Spinning Up，基础策略梯度](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于演员与评论家的目标分工。

<!-- book:footer -->
---

← 上一节 [7.4 策略梯度](pg.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.1 从 TRPO 到 PPO](ppo.md) →
<!-- /book -->

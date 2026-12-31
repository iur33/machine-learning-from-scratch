# Actor-Critic 与广义优势估计

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#gae) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#gae/ide) · [手写接口](../../labs/unit/gae.py) · [参考实现](../../labs/solutions/gae.py) <!-- handbook-navigation -->

你花半分做检查，最后通过了。这次选择到底好在第一步，还是只是碰巧遇上好结果？策略网络负责做决定，价值网络给出「走到这里通常能得多少分」。广义优势估计把近处和远处的偏差按比例合起来，为每一步提供一个可训练的信号。

## 给同一个状态的两个动作一个共同参照 {#advantage}

演员（Actor）输出策略 $\pi_\theta(a\mid s)$，评论家（Critic）用 $V_\phi(s)$ 估计当前策略接下来的平均回报。二者可以各用一个网络，也可以共享部分层，最后接不同输出头。以离散动作为例，输入一批前缀的表示 $H$。

| 张量 | 形状 | 预测什么 |
|---|---|---|
| $H$ | $B\times T\times D$ | 每次行动前的信息 |
| 策略权重 | $D\times A$ | 右乘后得到 $B\times T\times A$ 个分数 |
| 价值权重 | $D\times1$ | 右乘后挤掉末轴，得到 $B\times T$ 个标量 |

策略头最后一轴做 Softmax，输出动作概率。价值头要表达的回报可以为负，也可能大于 1，不应该在时间轴上做概率归一化。若 $H$ 的每一行已经读到了本次要预测的动作，价值基线就可能偷看答案。因果模型里记得与 [标签移位](https://iur33.github.io/dl-posttraining-handbook/#sft/align) 一起核对位置。

给一个动作的平均表现减去该状态下的通常水平，得到优势函数。

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

交卷问题中，起点通常为 1.18。检查优势 $1.3-1.18=0.12$，直接交卷优势 $1-1.18=-0.18$。按策略加权后 $0.6\times0.12+0.4\times(-0.18)=0$。这是理论优势的性质。有限样本和估得不准的价值网络都可能让样本均值偏离零。

## 一步误差为什么可以估计优势 {#delta}

先假设手中有完全正确的 $V^\pi$。当状态、动作给定，下一步仍有随机性。定义

$$
\delta_t=R_{t+1}+\gamma V^\pi(S_{t+1})-V^\pi(S_t)
$$

把终点价值设为 0。前两项在给定 $(s,a)$ 下的期望恰好是 [Bellman 方程](https://iur33.github.io/dl-posttraining-handbook/#bellman/derive) 里的动作价值。最后一项已经确定，可以直接提出期望。

$$
\mathbb E[\delta_t\mid s,a]=Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a)
$$

回到具体数字，检查后通过时误差为 $-0.5+0.9\times3-1.18=1.02$，出错时为 $-0.5+0.9\times(-1)-1.18=-2.58$。按条件概率平均 $0.75\times1.02-0.25\times2.58=0.12$。一次顺利的经历会给出远大于真实优势的估计。

实际只有近似的 $V_\phi$。若它在后继状态上长期估高，一步误差会把这个乐观偏差传给当前动作。能否多看几次真实奖励，减少对下一步价值的依赖？

## 两步、三步，再到任意步 {#telescope}

暂时省略下标 $\phi$，令 $V_t$ 表示行动前的估计。展开两个相邻的 TD 残差。

$$
\begin{aligned}
&\delta_t+\gamma\delta_{t+1}\\
&=r_{t+1}+\gamma V_{t+1}-V_t\\
&\quad+\gamma(r_{t+2}+\gamma V_{t+2}-V_{t+1})\\
&=r_{t+1}+\gamma r_{t+2}+\gamma^2 V_{t+2}-V_t
\end{aligned}
$$

中间估计 $V_{t+1}$ 一正一负正好消去。每多加一项，就再消去一个中间价值。累计 $n$ 项得到一个用 $n$ 次真实奖励、再借用一次尾部估计的优势。

$$
\hat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l+1}+\gamma^n V_{t+n}-V_t
$$

看得更远会减少中间的自举，但更多随机奖励也进入了估计。广义优势估计（Generalized Advantage Estimation，GAE）把不同长度的估计加权。为了看清尾项，先只剩三步。给一步、两步、三步的权重依次为 $1-\lambda,(1-\lambda)\lambda,\lambda^2$，三项和为 1。

- 第一个残差在三种长度中都有，所以系数为 1。
- 第二个残差只出现在后两种，系数为 $\gamma[(1-\lambda)\lambda+\lambda^2]=\gamma\lambda$。
- 第三个只在最后一种，系数为 $\gamma^2\lambda^2$。

一般形式就变成一串逐项衰减的残差，拆出第一项可以线性时间倒序计算。

$$
\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l},\qquad
\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}
$$

当 $\lambda=0$，只看一步残差。$\lambda=1$ 且直到真实终点时，所有中间估计都消去，只剩完整回报减去当前价值。若轨迹在中间截断，最后还会保留一个续值估计。

## 两个掩码分别管什么 {#boundary}

现在拿到的检查后通过轨迹为 $[-0.5,3]$，评论家暂时估计 $V(S)=1,V(B)=2$，终点价值 0。取 $\gamma=0.9,\lambda=0.5$。末步残差是 1，第一步是 0.3，往前传递后得到 $\hat A_0=0.3+0.45\times1=0.75$。

<!-- widget:gae -->

切到「外部截断」。你只采到检查这一步，已经看到了重置前的后继观测 $B$，但没有继续提交。此时还能用 $V(B)=2$，不能从下一局偷取后续奖励。再切到「真正终止」，想象规则变成检查后就立即结束，本步只收到 $-0.5$，不再有后继价值。

| 本步之后发生什么 | 下一状态价值是否保留 | 下一条记录的残差能否接上 |
|---|---|---|
| 同一回合继续 | 是 | 是 |
| 到达真正终点 | 否 | 否 |
| 采样提前截断并重置 | 用重置前的末观测估值 | 否 |

令 $d_t$ 表示真正终止，$c_t$ 表示需要切断后续递推。真正终止也要切断。把后继估计单独作为一张表传入很重要。自动重置环境里，下一条记录的起点可能已经换题了。

$$
\delta_t=r_{t+1}+\gamma(1-d_t)V_{t+1}^{\rm final}-V_t
$$

$$
\boxed{\hat A_t=\delta_t+\gamma\lambda(1-c_t)\hat A_{t+1}}
$$

任务定义本来就包含的有限时间预算可以构成真正终止，此时状态要带上剩余时间。人为限制采样段长度则常常只是外部截断。对语言模型的最大生成长度也要先看任务规则。若规定超长即失败并结束，和为了分段计算暂时停下，目标不同。

## 训练演员与评论家 {#code}

<!-- code:gae -->

`r, v, next_v` 都是 $[B,T]$，每个时间位置存一个标量。`masked_fill(terminated, 0.)` 先决定续值是否有效，再用 `cut` 处理后续残差。整段放在 `no_grad` 下，返回的都是本轮训练要使用的固定目标。例子没有填充，变长批次还要在有效尾部切断，并在最终归约时排除补位。

给定旧价值 $V^{\rm old}$ 和刚才算出的原始优势，构造回归目标 $\hat R=\hat A+V^{\rm old}$。第一步目标是 $0.75+1=1.75$。新评论家可最小化

$$
L_V=\frac{1}{2N}\sum_i(V_\phi(s_i)-\hat R_i)^2
$$

这里 $N$ 是有效行动数。演员使用的是优势，在 [策略损失](https://iur33.github.io/dl-posttraining-handbook/#pg/code) 中替代 $G-b$。一些实现会为了控制更新幅度标准化演员侧的优势。请先用原始优势做好价值目标，再单独标准化。否则评论家学到的数值尺度会随批次漂移。

## 动手验收 {#practice}

网页已给出残差，先只写倒序部分。再补 `labs/unit/gae.py`，运行 `python -m labs.check gae`。把两局拼起来，第二局第一步奖励改成一百万，第一局尾部的优势不得受到影响。再把截断前的后继价值从 2 改为 3，第一步的截断目标应增加 0.9。

下一章会用这些已经算好的优势，解决同一批经历反复训练时，新策略与采样策略偏离的问题。

<!-- widget:questions -->

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [GAE 原论文，第 3 节](https://arxiv.org/abs/1506.02438) 用于多步残差、加权展开以及偏差与方差的讨论。
- [Gymnasium 时间边界指南](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 用于区分终止与外部截断。这里给出两个独立掩码和重置前的价值输入。
- [Spinning Up，基础策略梯度](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于演员与评论家的目标分工。

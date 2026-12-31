# 策略梯度与 REINFORCE

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#pg) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#pg/ide) · [手写接口](../../labs/unit/pg.py) · [参考实现](../../labs/solutions/pg.py) <!-- handbook-navigation -->

假设检查后通过能得高分，可「检查」是从两个选项里随机抽出来的。抽样操作不能像矩阵乘法那样直接求导，模型为什么还能学会更常检查？我们先在一个能把答案全部列完的问题上求真梯度，再把它改写成只需采一条路径的估计。

## 先不用抽样，直接求出正确答案 {#exact}

沿用前面的交卷问题，折扣 0.9。将检查后可能发生的两种情况先平均，得到 $Q(S,\text{check})=1.3$，直接提交为 1。后面没有其他可学习的决定。用一个实数分数 $z$ 控制检查概率，$p=\sigma(z)$，直接提交的概率为 $1-p$。

$$
J(z)=(1-p)\times1+p\times1.3=1+0.3p
$$

$J$ 是从起点出发的期望回报，目标是增大它。对 $z$ 求导，已知 Sigmoid 的导数是 $p(1-p)$。

$$
\frac{dJ}{dz}=0.3p(1-p)
$$

当 $p=0.6$，导数是 $0.3\times0.6\times0.4=0.072$。这给了我们一个很好的裁判。无论后面把式子改写成什么样，抽样估计的平均都应该等于 0.072。

<!-- widget:bandit -->

图中已经把检查后的随机结果取了期望，所以「单次估计」仅保留抽动作的随机性。横着改变基线，观察平均值和方差。实际 REINFORCE 还会抽到不同的最终分数，因此多一层波动。

## 把概率的导数变成平均 {#score}

令每个动作得到的平均收益为 $q(a)$。先考虑一步问题，$q(a)$ 不直接依赖参数。有限动作集合下，期望可以写成加权和。对正概率使用对数的导数。

$$
\nabla_\theta\log \pi_\theta(a)
=\frac{\nabla_\theta\pi_\theta(a)}{\pi_\theta(a)}
$$

把右边的分母乘回去。这样就能把每一项凑成「出现概率 × 这个动作的贡献」。

$$
\begin{aligned}
\nabla J&=\sum_a q(a)\nabla\pi_\theta(a)\\
&=\sum_a\pi_\theta(a)\,q(a)\nabla\log\pi_\theta(a)\\
&=\mathbb E_{a\sim\pi_\theta}[q(a)\nabla\log\pi_\theta(a)]
\end{aligned}
$$

为什么这样改写有用？第一行要求把所有动作的结果都准备好，最后一行可以按当前策略采样。固定采到的动作，只对这个动作的**对数概率**求导，再乘它带来的收益。这里没有对抽签的结果求导。

回到二元选择。检查的对数概率导数为 $p(1-p)/p=1-p$，交卷的导数为 $-p(1-p)/(1-p)=-p$。当 $p=0.6$，抽到检查取 $1.3\times0.4=0.52$，抽到交卷取 $1\times(-0.6)=-0.6$。两项平均为

$$
0.6\times0.52+0.4\times(-0.6)=0.072
$$

单次样本可能给出负方向，长期平均仍指向真实梯度。若把策略里概率已被强制设为零的动作拿来计算对数，会越过这个推导的适用范围。尤其要注意采样时是否用了截断候选集。

## 不能把未来当常数时，改从整条轨迹推导 {#trajectory}

在多步问题里，某动作后能得到的收益还取决于后续策略。若直接把上一段里的 $q(a)$ 换成多步价值又假装它固定，就漏掉了策略对未来选择的影响。改为对完整轨迹取期望。

令 $R(\tau)=\sum_{k=0}^{T-1}\gamma^kR_{k+1}$。假设初始分布、环境转移和奖励规则没有可直接求导的策略参数依赖，且允许交换求导与期望。与 [轨迹分解](https://iur33.github.io/dl-posttraining-handbook/#mdp/trajectory) 对照，取对数会把连乘变成多项相加。

先把策略不直接控制的两项写成 $C(\tau)$。

$$
\begin{aligned}
&C(\tau)=\log\rho(s_0)\\
&\quad+\sum_t\log P(s_{t+1},r_{t+1}\mid s_t,a_t)
\end{aligned}
$$

剩下每个时刻选择动作的对数概率，累加起来就是参数直接出现的部分。

$$
\log p_\theta(\tau)=C(\tau)+\sum_t\log\pi_\theta(a_t\mid s_t)
$$

固定这条已经发生的轨迹再求导，初始与环境那两部分对参数的导数为零。轨迹分布仍然会随参数改变，这个影响由各时刻的策略得分捕获。

$$
\nabla J=\mathbb E_{\tau\sim\pi_\theta}
\left[R(\tau)\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\right]
$$

这里区分两种视角。问哪条轨迹会被抽到时看概率。把已采到的轨迹固定，沿参数方向比较它多容易出现时看似然。若奖励函数本身显式包含当前模型的可微量，还会有额外求导问题，不能无条件照搬这个式子。

## 为什么只用从当步起的回报 {#causality}

设 $H_t$ 是做第 $t$ 次决定前已经知道的历史。记 $g_t=\nabla\log\pi_\theta(A_t\mid S_t)$，它是与参数同形的向量。按当前策略对所有动作求平均，对数概率的梯度均值等于零。

$$
\begin{aligned}
\mathbb E[g_t\mid H_t]
&=\sum_a\nabla\pi_\theta(a\mid S_t)\\
&=\nabla\sum_a\pi_\theta(a\mid S_t)\\
&=\nabla 1=0
\end{aligned}
$$

在同一段历史下，已经发生的奖励不会因这次选了哪个动作而改变。将任何一个已知的过去奖励乘到上式左边，条件均值仍为零。于是可以从第 $t$ 项的权重里消掉所有过去的奖励，保留

$$
\sum_{k=t}^{T-1}\gamma^k R_{k+1}
=\gamma^t\sum_{j=0}^{T-t-1}\gamma^j R_{t+j+1}
=\gamma^tG_t
$$

得到本节的有限时域、从初始状态计折扣的版本。

$$
\boxed{\nabla J=\mathbb E\left[\sum_t\gamma^t G_t\,g_t\right]}
$$

有些实现不写外面的 $\gamma^t$。有些直接取 $\gamma=1$，有些已经把折扣放到状态采样分布中，还有些采用不同的近似目标。比较实现时先看从什么目标出发和怎样抽时间步。本页网页题明确用起点折扣，不在时间轴上再求平均。

## 基线怎样减小波动 {#baseline}

把任何给定状态下与当前抽到哪个动作无关的量 $b(s)$ 乘上得分梯度，按动作取期望也为零。因此可以将 $G_t$ 换成 $G_t-b(S_t)$。这里把基线作为本次更新的固定权重。它可以由另一个网络预测，但策略损失不应沿这条权重路径反传。

取 $b=V(S)=1.18$。沿用图中已平均后续结果的一步问题。

| 动作 | 概率 | $q-b$ | 对数概率对 $z$ 的导数 | 单次估计 |
|---|---:|---:|---:|---:|
| 交卷 | 0.4 | −0.18 | −0.6 | 0.108 |
| 检查 | 0.6 | 0.12 | 0.4 | 0.048 |

均值仍为 $0.4\times0.108+0.6\times0.048=0.072$。方差从无基线时的 $0.301056$ 降到了 $0.000864$。你甚至可以把基线调到 1.12，让两种动作的估计都等于 0.072。**状态价值是常用基线，不保证在每个例子中都把梯度方差降到最低。**

为什么 1.12 恰好奏效？只要求 $(1-b)(-0.6)=(1.3-b)0.4$，移项得到 $b=1.12$。若重复实验时还要抽到通过或出错，两种检查结果的回报不同，不可能只靠一个常数消除全部波动。

## 把上升方向交给最小化优化器 {#code}

把一批轨迹排成 $[B,T,A]$ 的未归一化分数，动作编号、回报与基线都是 $[B,T]$。每行是一条同长度轨迹，$A$ 是动作数。先沿动作轴取 `log_softmax`，再用每个时间步真实抽到的编号取值。

$$
L_{\rm PG}=-\frac1B\sum_{i,t}\gamma^t
\operatorname{sg}(G_{it}-b_{it})\log\pi_\theta(a_{it}\mid s_{it})
$$

$\operatorname{sg}$ 表示数值照用，但不沿这个量求导。负号把要最大化的方向换成优化器默认的下降方向。这个标量是让自动微分给出所需梯度的替代损失，数值本身不等于负回报。

<!-- code:pg -->

`actions[..., None]` 增加长度 1 的动作轴，用 `gather` 取出一项后去掉它。时间权重是 $[T]$，广播到每条轨迹。最后一步先沿时间求和，再对轨迹平均。变长轨迹应另传有效动作掩码，不让补位成为一个真实行动。

如果动作是连续的，策略可以输出高斯分布的均值与标准差。此时对数项对应观测动作处的对数密度，单点概率为零。相同的得分函数方法在相应正则条件下仍可用，代码还要沿动作分量汇总联合对数密度。

## 静默错误与验收 {#practice}

常见错法是用 `argmax` 选动作再声称按原策略抽样，或用旧模型多轮产生的数据直接套同策略公式。两者改变了取期望的分布。另一个错误是让基线梯度从策略损失流回价值网络。检查时给回报和基线都打开梯度，单独反传策略损失，它们不该收到这一项的梯度。

网页题手写 REINFORCE。再补 `labs/unit/pg.py`，运行 `python -m labs.check pg`。先让两动作的精确导数与自动微分一致，再解释多动作时为什么第 $i$ 个分数的导数是 $p_i(q_i-\sum_jp_jq_j)$。这恰好复用了 [Softmax 的非对角项](https://iur33.github.io/dl-posttraining-handbook/#softmax)。

<!-- widget:questions -->

运行 `python -m labs.gradients pg` 可[核对两个动作的梯度](https://iur33.github.io/dl-posttraining-handbook/#setup/gradients)。两个分数一起加一时概率不变，这对两行导数的和有什么要求？

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [David Silver，策略梯度](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-7-policy-gradient-methods.pdf) 用于从一步选择走到多步控制。
- [Spinning Up，策略优化的推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) 用于轨迹对数概率、因果性与基线。这里额外保留了起点折扣的外层幂。
- [Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于核对采样、策略更新与独立价值回归的顺序。

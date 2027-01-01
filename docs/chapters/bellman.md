# 7.2　价值函数、Bellman 方程与动态规划

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 7 章　强化学习基础](../../README.md#chapter-7)　·　[代码](#code-bellman)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#bellman)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#bellman/ide)

建议先读　[7.1 MDP 与折扣回报](mdp.md)

<details>
<summary>本节目录</summary>

- [01　固定起点，还是再固定第一个动作](#values)
- [02　把后半段换成一次查表](#derive)
- [03　手算一次状态备份](#backup)
- [04　写成一组线性方程](#matrix)
- [05　评估一个策略和寻找最好策略](#dp)
- [06　实现时哪一轴会消掉](#code)
- [07　手算与验收](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

昨天有一次检查把答案改错了。你想知道的是「下次遇到同样情况，检查平均能得到多少分」。把每条路径都列出来当然可以，但如果后半段完全相同，能不能只算一次？这就是价值函数和动态规划在做的事。

<a name="values"></a>

## 固定起点，还是再固定第一个动作

当环境和策略不随时间变化，且状态包含所有必要信息，价值只需依赖当前状态。若有限时长会影响选择，应把剩余步数也放进状态。

沿用 [交卷例子](mdp.md#step)。在 $`S`$ 处，有时交卷、有时检查。若只告诉你当前状态，必须把两种可能都算进来。如果再告诉你第一个动作已经决定为检查，就只剩检查后通过和出错两种可能。后续仍按策略 $`\pi`$ 行动。

```math
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]
```

```math
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
```

两个量都是标量。第一项叫状态价值，第二项叫动作价值。给所有离散状态排列后，分别得到长度为状态数的向量和「状态数 × 动作数」的表。在连续状态问题中，可以用网络近似这两个函数。

把状态下互斥的动作分支逐个展开，用该状态下的策略概率加权。这是一次全期望公式。

```math
\boxed{V^\pi(s)=\sum_a\pi(a\mid s)\,Q^\pi(s,a)}
```

每项 $`Q`$ 已经在第一个动作确定的前提下对后续取过期望。上式外层只需对首次动作的不确定性再平均一次。把策略换成「每次都检查」，接下来若还有决策，相应的动作价值本身也可能改变。

<a name="derive"></a>

## 把后半段换成一次查表

回报满足 $`G_t=R_{t+1}+\gamma G_{t+1}`$。代入动作价值的定义，再把可能的后继状态和奖励分开枚举。

```math
Q^\pi(s,a)=\mathbb E_\pi[R_{t+1}+\gamma G_{t+1}\mid s,a]
```

假设后续策略只依赖当前状态，当前状态已包含未来决策需要的信息。到达 $`s'`$ 后，从此再走下去的期望就是 $`V^\pi(s')`$。因此

```math
Q^\pi(s,a)=\sum_{s',r}P(s',r\mid s,a)
\left[r+\gamma V^\pi(s')\right]
```

把即时奖励的平均记为 $`\bar r(s,a)`$，把 $`r`$ 加掉后得到状态转移概率 $`P(s'\mid s,a)`$，就有

先固定下一状态 $`s'`$。由马尔可夫性，从那里继续的期望就是 $`V^\pi(s')`$。按转移概率平均 $`r+\gamma V^\pi(s')`$ 得动作价值，再按策略平均各动作价值得状态价值。

```math
Q^\pi(s,a)=\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')
```

这里没假设奖励与后继独立。把一个和拆成两个和，用的是期望的线性性质。终点的续值约定为 0，进入终点时得到的奖励已经包含在 $`\bar r`$ 里。

你可以把刚才的 $`Q`$ 代回 $`V`$，得到只含 $`V`$ 的方程。也可以把 $`V^\pi(s')`$ 展开成多个动作，得到只含 $`Q`$ 的方程。两种写法描述同一次「后继平均，再加当前奖励」。

```math
Q^\pi(s,a)=\bar r(s,a)+\gamma
\sum_{s'}P(s'\mid s,a)\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')
```

<a name="backup"></a>

## 手算一次状态备份

备份（backup）在这里指拿后继估计计算当前状态的新估计。先把终点设为 0，再看 $`B,C`$。这两个状态只需提交，所以 $`V(B)=3,V(C)=-1`$。

```math
Q(S,\text{submit})=1+\gamma\cdot0=1
```

```math
\begin{aligned}
V_{\rm next}&=0.75\times3-0.25\\[0pt]
&=2\\[0pt]
Q(S,\text{check})&=-0.5+\gamma V_{\rm next}\\[0pt]
&=-0.5+2\gamma
\end{aligned}
```

代入 $`\gamma=0.9`$ 得 1.3。若检查概率为 0.6，$`V^\pi(S)=0.4\times1+0.6\times1.3=1.18`$，与枚举三条完整路径完全一样。固定策略的价值和当前最好的动作价值相差 0.12。

图里有两个容易混淆的平均数。直接交卷保证拿到 1 分。若已决定检查，就只需在通过得 3 分和出错扣 1 分之间求平均。先算 $`0.75\times3+0.25\times(-1)=2`$，再折扣并扣去检查成本，得到 1.3。这里没有乘检查概率 $`p`$，因为决定已经做了。

<!-- book:widget:bellman -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/bellman-1.png">
  <img src="../images/figures/bellman-1.png" width="100%" alt="图 7.2-1　先比较两个动作，再按策略求平均">
</picture>

**图 7.2-1　先比较两个动作，再按策略求平均。** 交卷的价值为 1，检查的价值为 1.3。若总选更好的动作，起点价值为 1.3。若只以 0.6 的概率检查，则起点价值为 0.4 × 1 + 0.6 × 1.3 = 1.18。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#bellman/backup)
<!-- /book -->

只把 $`p`$ 从 0.6 改成 1。两个动作各值多少分都没变，变的是选动作的频率。策略的平均回报现在也到了 1.3。图中的“贪心”指每次都选当前价值最高的动作。

哪种折扣下更值得检查？解不等式 $`-0.5+2\gamma\gt{}1`$ 得 $`\gamma\gt{}0.75`$。把上图的滑块拖到 0.75，两种动作正好相同。这时无论怎么改变检查概率，策略价值都不变。

<a name="matrix"></a>

## 写成一组线性方程

现在允许转移有环。比如到达某个状态后还可能回到原地，不能再从一个明确的最后状态倒推。固定策略后，记非终止状态数为 $`S`$，动作数为 $`A`$，用下标 $`i,j`$ 区分当前状态和下一状态。每个状态一行，每个后继一列，价值沿列向量放。

| 表 | 形状 | 如何读 |
|---|---|---|
| 转移 $`P`$ | $`S\times A\times S`$ | 固定前两轴，最后一轴列出到各非终止状态的概率 |
| 奖励 $`R`$ 与策略 $`\Pi`$ | $`S\times A`$ | 当前状态下各动作的奖励均值与选择概率 |
| 策略转移 $`P_\pi`$ | $`S\times S`$ | 按当前策略消去动作轴 |
| 状态价值 $`v`$ | $`S`$ | 代码用一维张量，数学上当作列向量 |

```math
(P_\pi)_{ij}=\sum_a\Pi_{ia}P_{iaj},\qquad
(r_\pi)_i=\sum_a\Pi_{ia}R_{ia}
```

先看形状。`policy[..., None]` 变成 $`[S,A,1]`$，对每个后继使用同一个动作概率。逐元素乘 $`P`$，再对中间的动作轴求和，正好得到 $`[S,S]`$。$`P_\pi v`$ 的内轴是**所有可能的后继状态**，每个当前状态得到一个数字。

用 $`N_S`$ 记非终止状态数。按 S、B、C 排列，检查概率为 p 时，起点那行转移为 $`(0,0.75p,0.25p)`$。少掉的 $`1-p`$ 直接进入价值为零的终点。

```math
v=r_\pi+\gamma P_\pi v,\qquad
(I-\gamma P_\pi)v=r_\pi
```

若 $`0\le\gamma\lt{}1`$ 且非负转移行和不超过 1，线性系统可逆。求值时直接解方程，不必显式求逆。若 $`\gamma=1`$ 且存在永不终止的环，可逆性与回报有限性都要另查。例如每次都拿 2 分并回到自身，折扣 0.8 时 $`v=2+0.8v`$ 给出 10。折扣 1 时就没有这个有限解。

提取向量前先写 $`v=Iv`$，得到 $`(I-\gamma P_\pi)v=r_\pi`$。当折扣小于 1 且每行转移和不超过 1，可把逆矩阵理解为未来各步的折扣累加。

<a name="dp"></a>

## 评估一个策略和寻找最好策略

如果只想评估给定策略，反复做 $`v_{k+1}=r_\pi+\gamma P_\pi v_k`$。寻找最优价值时，在每个状态比较所有合法动作的预期结果。

```math
q_{k+1}(s,a)=\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_k(s')
```
```math
v_{k+1}(s)=\max_a q_{k+1}(s,a)
```

**先对未知后果取期望，再对可选动作取最大值。** 如果把最大值放到每个随机结果里，就仿佛提前知道检查会成功还是失败。策略做决定时没有这份信息。

从零表开始做同步价值迭代，一轮内所有状态都只读取旧值。第 1 轮得到 $`(1,3,-1)`$。第 2 轮才把检查的远期收益传回 $`S`$，得到 $`(1.3,3,-1)`$。若你第 1 轮就得到 1.3，检查是否在循环中提前写回。同轮就地更新本身可以是一种算法，但与这道同步题的中间值不同。

为什么反复更新会靠近正确答案？若两张旧表最坏相差 $`e`$，同一动作取非负加权平均后相差至多 $`e`$，再乘折扣至多 $`\gamma e`$。两个动作集合的最大值之差也不会超过逐项差的最大值。因此 $`\gamma\lt{}1`$ 时，反复使用同一个最优备份会把最坏差距逐轮缩小。

从零表开始，首次检查只见 $`-0.5`$，交卷为 1。第一轮结束才得到 B、C 的 3 和负 1。第二轮检查变成 $`-0.5+0.9(0.75\times3-0.25)=1.3`$。

| 方法 | 先给什么 | 一轮做什么 |
|---|---|---|
| 策略评估 | 固定策略和环境模型 | 按策略期望更新 |
| 策略迭代 | 初始策略和环境模型 | 评估当前策略，再按它的动作价值贪心改进 |
| 价值迭代 | 初始价值和环境模型 | 直接做最优备份，最后取贪心动作 |

<a name="code"></a>

## 实现时哪一轴会消掉

<!-- book:code:bellman -->
<a name="code-bellman"></a>

[查看源文件 `bellman.py`](../../labs/solutions/bellman.py)

```python
"""7.2 末状态不入表。转移概率行和不足 1 的部分流入终点，续值为零。"""
import torch


def backup(p, reward, policy, value, gamma):
    """p[S,A,S]，期望即时奖励与策略 [S,A]，旧值 [S]。返回 Q 表、策略与贪心备份。"""
    q = reward + gamma * (p @ value)
    return q, (policy * q).sum(-1), q.max(-1).values


def evaluate(p, reward, policy, gamma):
    """解固定策略的线性方程，要求系统可逆，返回 [S]。"""
    trans = (policy[..., None] * p).sum(1)
    r = (reward * policy).sum(1)
    eye = torch.eye(len(r), device=r.device, dtype=r.dtype)
    return torch.linalg.solve(eye - gamma * trans, r)


def iterate(p, reward, gamma, steps):
    """初值为 0，同步做 steps 次最优备份，返回最后的 V 表。"""
    v = reward.new_zeros(reward.size(0))
    for _ in range(steps):
        v = (reward + gamma * (p @ v)).max(-1).values
    return v
```

**预期输出 · 仅定义，不打印**

只有一个状态，两种动作都会立即结束，转移表全为 0。即时奖励分别为 1 和 3，策略选两者的概率各为一半，backup 依次返回 [[1,3]]、[2]、[3]。
<!-- /book -->

`p @ value` 直接把 $`[S,A,S]`$ 的最后一轴与 $`[S]`$ 相乘，保留 $`[S,A]`$。`max(-1).values` 消去动作轴。若某个状态下只有一个合法动作，例子通过复制那一个动作保持矩形，两个列值相同。一般任务应在求最大值前屏蔽非法动作，尤其不能用零填充盖过所有负动作。

`[3,2,3] @ [3]` 给出 `[3,2]`，消去的是后继状态轴。再沿动作轴取加权和或最大值，剩下每个当前状态的一个数。

<a name="practice"></a>

## 手算与验收

把 $`B,C`$ 两个状态的价值交换，重新算一次 $`Q(S,\text{check})`$。转移概率是否也应该交换？如果你只是改了两种后果的得分，就保持原转移不变。如果只改状态编号，价值和转移的列必须同步重排。

用网页分别求给定策略和贪心动作的价值。补完 `labs/unit/bellman.py`，运行 `python -m labs.check bellman`。至少用一个有环例子和一个带终止概率的例子交叉检查。下一节假设你拿不到环境转移表，只能靠样本学习。

取状态顺序 S、B、C，后继价值填 `[0,3,-1]`。S 的检查行填 `[0,.75,.25]`，交卷行全零。折扣 0.9 时 Q 行应为 1.3 和 1。只有一个动作的状态可把同一动作复制到两列。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 折扣为 0.75 时，把检查概率从 0 改为 1，起点价值如何变化？**

- A. 变成 1.3
- B. 仍是 1
- C. 变成 0.75

<details>
<summary>核对答案与理由</summary>

**B**　检查的动作价值是 −0.5+2×0.75=1，恰好等于直接交卷。

</details>

**2. 转移张量为 [3,2,3]，右乘长度为 3 的价值向量，保留什么？**

- A. [3,2]
- B. [3,3]
- C. [2,3]

<details>
<summary>核对答案与理由</summary>

**A**　消去的是最后的后继状态轴，留下当前状态和动作。

</details>

**3. 同一状态两个合法动作价值为 −2 和 −1，用零补齐非法动作直接求最大值会怎样？**

- A. 得到 −2
- B. 得到 −1
- C. 错误地得到 0

<details>
<summary>核对答案与理由</summary>

**C**　零比两个合法值都大，必须先屏蔽非法动作。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-bellman"></a>

#### 单状态 Bellman 备份

p 的每一行是一个动作到各非终止状态的转移概率，缺少的概率为终止。r、pi 分别是各动作的即时奖励和策略概率，v 为后继状态价值。返回 [固定策略的新价值, 贪心的新价值]。

- p · 动作数 × 后继状态数，非负且各行和不超过 1
- r · 每个动作的期望即时奖励
- pi · 一行策略概率
- v · 后继状态价值列表
- gamma · 折扣，0 到 1

按策略加权的价值、最优动作的价值，依次放在同一个列表中。

```python
def solve(p, r, pi, v, gamma):
    # 先按 p 的每一行对 v 求期望，补上折扣和即时奖励。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#bellman/ide/bellman)

**两次期望**

输入　`[[[0,1],[1,0]],[1,0],[0.75,0.25],[1,2],0.5]`

输出　`[1.625,2]`

先按 p 的每一行对 v 求期望，补上折扣和即时奖励。

<details>
<summary>逐步提示</summary>

1. 先按 p 的每一行对 v 求期望，补上折扣和即时奖励。
2. 最后一层是在动作之间取加权平均或最大值。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**两次期望**

```json
{"input":[[[0,1],[1,0]],[1,0],[0.75,0.25],[1,2],0.5],"expected":[1.625,2]}
```

先按 p 的每一行对 v 求期望，补上折扣和即时奖励。

**含终止概率**

```json
{"input":[[[0,0.5],[0,0]],[2,1],[1,0],[1,2],0.5],"expected":[2.5,2.5]}
```

最后一层是在动作之间取加权平均或最大值。

**全为负值**

```json
{"input":[[[0],[0]],[-2,-1],[0.5,0.5],[4],0.9],"expected":[-1.5,-1]}
```

最后一层是在动作之间取加权平均或最大值。

**交卷与检查**

```json
{"input":[[[0,0],[0.75,0.25]],[1,-0.5],[0.4,0.6],[3,-1],0.9],"expected":[1.18,1.3]}
```

先算检查动作的 1.3，再按策略混合。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(p, r, pi, v, gamma):
    q = [a+gamma*sum(t*x for t,x in zip(row,v))
         for a,row in zip(r,p)]
    return [sum(t*x for t,x in zip(pi,q)),max(q)]
```

</details>

**完整手写任务**　补全 [labs/unit/bellman.py](../../labs/unit/bellman.py)，从 仓库或练习包根目录运行 `python -m labs.check bellman`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [David Silver，第 2 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-2-mdp.pdf) 用于条件期望与 Bellman 方程的几种写法。
- [第 3 讲，动态规划](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-3-planning-by-dynamic-programming-.pdf) 用于策略迭代、价值迭代和收缩性质。交卷例子额外展示了一个折扣临界点。

<!-- book:footer -->
---

← 上一节 [7.1 MDP 与折扣回报](mdp.md)　·　[全书目录](../../README.md#contents)　·　下一节 [7.3 从 MC、TD 到 DQN](td.md) →
<!-- /book -->

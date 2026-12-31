# 7.3　从 MC、TD 到 DQN

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 7 章　强化学习基础](../../README.md#chapter-7)　·　[代码](#code-td)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#td)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#td/ide)

建议先读　[7.2 价值函数与动态规划](bellman.md)

<details>
<summary>本节目录</summary>

- [01　拿不到转移表怎么办](#sample)
- [02　用一个还在学习的数代替未来](#td)
- [03　后继状态里还有选择时](#control)
- [04　状态太多，就让网络输出一行表](#dqn)
- [05　为什么语言模型后训练通常先学策略梯度](#bridge)
- [06　不会报错的错法](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

如果你只知道这一局检查花了半分，还没看见最终得分，能不能先更新一次判断？可以，代价是要借用一项还不完全可信的估计。顺着这笔账，你能分清蒙特卡洛、时序差分、SARSA 和 Q-Learning。

<a name="sample"></a>

## 拿不到转移表怎么办

前一节直接拿到了「检查后通过概率为 0.75」。换成一个真实环境，你也许只能提交一次动作，看到一个结果。即便知道所有可能转移，枚举后继的代价也可能高得无法承受。

先固定策略，只评价检查动作。你连续尝试四次，经历三次通过、一次出错，回报依次为 $`2.2,2.2,-1.4,2.2`$。四个数的平均是 1.3。小样本恰巧与理论一致，换四次经历未必如此。

蒙特卡洛（Monte Carlo，MC）方法用完整经历的回报估计期望。设前 $`n-1`$ 个样本的均值为 $`Q_{n-1}`$，第 $`n`$ 次样本为 $`G_n`$。不必一直存下所有历史回报。

```math
\begin{aligned}
Q_n&=\frac{(n-1)Q_{n-1}+G_n}{n}\\[0pt]
&=Q_{n-1}+\frac1n(G_n-Q_{n-1})
\end{aligned}
```

每次把旧估计朝这次观测值移动一小步。第一次看到 $`2.2`$，第二次没变，第三次见到 $`-1.4`$ 后变为 $`2.2+(-3.6)/3=1`$，第四次变为 $`1+(2.2-1)/4=1.3`$。学习率 $`1/n`$ 让每个历史样本在最终均值中权重相同。固定学习率则让新观测占更大比重。

同一局可能反复回到同一状态。首次访问 MC 只用该局第一次到达后的回报，每次访问 MC 会把各次到达都用上。后者的多个样本共享一段未来，不应把它们当成独立重复实验来估计误差条。

<a name="td"></a>

## 用一个还在学习的数代替未来

把 $`G_t=R_{t+1}+\gamma G_{t+1}`$ 中还未看到的 $`G_{t+1}`$ 换成当前的价值估计 $`V(S_{t+1})`$。用自己下一步的估计来构造今天的目标，叫**自举**。一步时序差分 TD(0) 的目标和误差为

```math
y_t=R_{t+1}+\gamma(1-d_t)V(S_{t+1}),\qquad
\delta_t=y_t-V(S_t)
```

```math
V(S_t)\leftarrow V(S_t)+\eta\delta_t
```

$`d_t`$ 只标记任务真正结束。$`y_t`$ 与当前预测的差叫 TD 误差，它比较的是两个价值估计所暗示的结果。它和分类任务里的预测减标签含义不同，符号方向也要留意。

举例，当前 $`V(S)=1`$，检查后已知到了 $`B`$，但你还没提交。当前估计 $`V(B)=2`$，折扣 0.9，学习率 0.1。一步目标是 $`-0.5+0.9\times2=1.3`$，误差 0.3，起点更新到 1.03。若等到最后得到 3 分，MC 目标为 2.2，起点会更新到 1.12。

两种方法都从当前估计 1 出发，朝各自的目标走十分之一。左边等到实际拿到 3 分，用 $`1+0.1(2.2-1)=1.12`$。右边在检查后就用估计值 2，算得 $`1+0.1(1.3-1)=1.03`$。

<!-- book:widget:targets -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/td-1.png">
  <img src="../images/figures/td-1.png" width="100%" alt="图 7.3-1　同一步更新的两种目标">
</picture>

**图 7.3-1　同一步更新的两种目标。** 这条轨迹最终得 3，而下一状态的当前估计是 2。蒙特卡洛用前者得到目标 2.2，一步时序差分用后者得到 1.3。从估计值 1 出发，两种更新分别到 1.12 和 1.03。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#td/td)
<!-- /book -->

这次 TD 目标数值恰好也等于前面算出的检查动作真实期望 1.3。这里借的是单个观测后继的近似价值 2，并没有用到 0.75。把 $`V(B)`$ 改为 1.5，TD 目标会变为 0.85，环境的真实转移规律则丝毫未变。若勾选“检查后立即终止”，就等于换了一套规则，检查花去半分后游戏直接结束。此时两边都没有后续收益，目标同为 $`-0.5`$。

| 方法 | 下一步是枚举还是采样 | 更远的未来怎么处理 |
|---|---|---|
| 动态规划 | 枚举已知环境的转移 | 使用旧价值表 |
| 完整回合 MC | 采样 | 沿实际经历一直算到结束 |
| 一步 TD | 采样 | 立即接上旧价值估计 |

策略固定、按该策略采样且真实终止时，完整回报在给定状态下的均值对应策略价值。一次样本包含所有后续随机性，方差可能很大。TD 目标能更早产生，通常减少一部分随机性，也会带入估计误差。不能脱离任务断言两者中谁必然收敛更快。

<a name="control"></a>

## 后继状态里还有选择时

现在给后继状态增加两个合法动作。它们的估计价值是 2 和 5。行为策略为了探索，实际选了第一个。当前动作价值 $`q=3`$，已拿到奖励 1，折扣 0.9。我们要更新的是当前已经执行的动作，不要把它和后继动作混在一起。

**SARSA** 用一组相邻的状态、动作、奖励、后继状态、后继动作。后继动作由正在评估的策略实际选出，这称为同策略更新。

```math
y_{\text{SARSA}}=1+0.9\times2=2.8
```

**Q-Learning** 允许数据由带探索的策略产生，目标假设下一步按当前动作价值贪心选择。这是异策略学习的一种方式。它最大化的是可选动作的价值，不能挑选尚未发生的随机环境结果。

```math
y_{\text Q}=1+0.9\max(2,5)=5.5
```

学习率同为 0.1，前者更新为 $`3+0.1(2.8-3)=2.98`$，后者更新为 $`3+0.1(5.5-3)=3.25`$。一条经历可以让两种算法朝相反方向走。

若已知后继策略概率为 $`(0.2,0.8)`$，还可以用后继动作的概率加权平均 $`0.2\times2+0.8\times5=4.4`$ 构造 Expected SARSA 目标。它减少了抽取后继动作带来的随机性，后继状态本身的采样噪声仍然存在。

<a name="dqn"></a>

## 状态太多，就让网络输出一行表

表格里每个状态都有独立参数。换成图片或文本前缀，几乎见不到完全相同的状态。深度 Q 网络（DQN）输入一批状态，输出每个离散动作的价值。相似输入可以共享参数，更新一条样本也可能改变其他状态的预测。

| 量 | 形状 | 含义 |
|---|---|---|
| 在线网络 $`Q_\theta(s,\cdot)`$ | $`B\times A`$ | 要被更新的所有候选值 |
| 已选动作 $`a`$ | $`B`$ | 每个样本一个整数下标 |
| 后继目标网络 $`Q_{\bar\theta}(s',\cdot)`$ | $`B\times A`$ | 构造相对稳定的监督目标 |
| 当前选中值与目标 | 各 $`B`$ | 每条转移恰好比较一对数字 |

常用 DQN 维护一份更新较慢的目标网络。经验回放把过去的转移存进缓冲区，再抽样构成一个批次，减轻相邻帧高度相关的问题。目标与当前预测写成

```math
y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a'),\qquad
e=Q_\theta(s,a)-y
```

训练只对当前预测侧求导。若让梯度穿过 $`y`$，就可能靠同时挪动尺子来缩小误差。练习用平滑 L1，分界点设为 1，小误差时近似平方损失，大误差时斜率幅度封顶。

```math
\ell(e)=\begin{cases}
e^2/2,&|e|\lt{}1\\[0pt]
|e|-1/2,&|e|\ge1
\end{cases}
```

<!-- book:code:td -->
<a name="code-td"></a>

[查看源文件 `td.py`](../../labs/solutions/td.py)

```python
"""7.3 离散动作。TD 目标作为常数，真实终止的后继价值为零。"""
import torch
from torch.nn import functional as F


def target(r, done, next_q, gamma, action=None):
    """r、done 为 [B]，next_q 为 [B,A]。若给出实际后继动作 [B] 用 SARSA，否则取最大值。"""
    if action is None:
        v = next_q.max(-1).values
    else:
        v = next_q.gather(1, action[:, None]).squeeze(1)
    return (r + gamma * v.masked_fill(done, 0.)).detach()


def dqn_loss(q, act, y):
    """q[B,A]，实际动作和目标 [B]。只拟合已选动作，返回 Smooth L1 均值。"""
    chosen = q.gather(1, act[:, None]).squeeze(1)
    return F.smooth_l1_loss(chosen, y.detach(), beta=1.)
```

**预期输出 · 仅定义，不打印**

即时奖励为 1，折扣为 0.5，后继动作价值为 [2,4]。不指定动作时，target 在未终止时给出 3，真正终止时只保留奖励 1。
<!-- /book -->

`gather(1, act[:, None])` 用每一行自己的动作编号从动作轴取一个数，形状先变成 $`[B,1]`$。`squeeze(1)` 只移除第二轴，批量为 1 时仍保留批轴。函数接收已经算好的目标网络输出，完整算法还要决定何时更新目标网络、怎样探索和怎样抽样。

<a name="bridge"></a>

## 为什么语言模型后训练通常先学策略梯度

DQN 的输出是一组动作价值，执行时还需一个基于这些值的选择规则。一个自回归语言模型本来就能给出下一个词的概率。偏好对齐常常还需要比较新旧策略或约束与原模型的距离。直接优化这份概率分布，能够复用已有的生成与对数概率计算。这也是下一节选择沿 [策略梯度](pg.md) 继续的理由。

这不表示价值函数从此消失。Actor-Critic 会重新使用状态价值来评价本次动作相对通常水平如何。在理解它之前，只需能区分「评估状态的好坏」与「直接调整动作概率」。

<a name="practice"></a>

## 不会报错的错法

若当前值形状 $`[B,1]`$，目标形状 $`[B]`$，逐元素相减可能广播成 $`[B,B]`$，每个样本与整批目标都比较了。测试时至少用三条不同动作的转移，并明确断言两边形状相等。另一个错误是把所有后继动作的负值和 0 一起取最大值，凭空创造了一个免费退出动作。

网页题先手写 Q-Learning 的一次更新。再写 `labs/unit/td.py`，运行 `python -m labs.check td`。额外给目标张量打开梯度，检查反传后它仍无梯度，并核对在线网络这一行只有被选中的动作直接收到损失信号。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 下一状态两个动作值为 2 和 5，真正执行的是第一个。SARSA 和 Q-Learning 分别用哪个值？**

- A. 5 和 5
- B. 2 和 2
- C. 2 和 5

<details>
<summary>核对答案与理由</summary>

**C**　前者跟着实际动作，后者使用后继状态的最大合法动作价值。

</details>

**2. 转移真正终止，奖励为 −2，缓存里后继最大值为 99。一步目标？**

- A. −2
- B. 0
- C. 97

<details>
<summary>核对答案与理由</summary>

**A**　终止后没有续值，但进入终点时收到的 −2 仍属于当前动作。

</details>

**3. 当前选中值 [4,1] 与目标 [4] 直接相减，可能出现什么形状？**

- A. [4]
- B. [4,4]
- C. 一定报错

<details>
<summary>核对答案与理由</summary>

**B**　右对齐后 [4] 相当于 [1,4]，两个单例轴分别展开，产生了跨样本比较。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-td"></a>

#### 更新一个动作价值

q 是当前动作价值，r 是奖励，future 是下一状态的候选动作价值列表。非空时使用最大值，空列表表示终止。返回一次 Q-Learning 更新后的数值。

- q · 旧动作价值
- r · 当前奖励
- future · 后继动作价值，可以是空列表
- gamma · 折扣，0 到 1
- lr · 更新率，0 到 1

更新后的单个动作价值。

```python
def solve(q, r, future, gamma, lr):
    # 先构造一步目标。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#td/ide/td)

**后继最大值**

输入　`[3,1,[2,5],0.9,0.1]`

输出　`3.25`

先构造一步目标。

<details>
<summary>逐步提示</summary>

1. 先构造一步目标。
2. 只走目标与当前值之差的 lr 倍。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**后继最大值**

```json
{"input":[3,1,[2,5],0.9,0.1],"expected":3.25}
```

先构造一步目标。

**真实终点**

```json
{"input":[3,1,[],0.9,0.1],"expected":2.8}
```

只走目标与当前值之差的 lr 倍。

**最佳动作仍为负**

```json
{"input":[0,0,[-5,-3],0.5,1],"expected":-1.5}
```

只走目标与当前值之差的 lr 倍。

**更新率为零**

```json
{"input":[4,0,[1,5],0.9,0],"expected":4}
```

更新率控制移动的距离。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(q, r, future, gamma, lr):
    target = r + gamma*(max(future) if future else 0)
    return q + lr*(target-q)
```

</details>

**完整手写任务**　补全 [labs/unit/td.py](../../labs/unit/td.py)，从 仓库或练习包根目录运行 `python -m labs.check td`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [David Silver，第 4 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-4-model-free-prediction-.pdf) 与 [第 5 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-5-model-free-control-.pdf) 用于区分预测、控制、同策略和异策略。
- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) 引出经验回放和神经网络逼近。
- [PyTorch 的 DQN 教程](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) 用于目标网络、按动作取值与平滑 L1 的实现。这里单独抽出了最易错的目标和损失两步。

<!-- book:footer -->
---

← 上一节 [7.2 价值函数与动态规划](bellman.md)　·　[全书目录](../../README.md#contents)　·　下一节 [7.4 策略梯度](pg.md) →
<!-- /book -->

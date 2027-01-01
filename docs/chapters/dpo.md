# 8.3　DPO 如何从偏好对直接更新策略

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-dpo)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#dpo)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#dpo/ide)

建议先读　[8.2 奖励模型与 RLHF](rlhf.md)　·　[1.4 熵、KL 与知识蒸馏](kl.md)

<details>
<summary>本节目录</summary>

- [01　三条训练路径在哪一步分开](#offline)
- [02　固定一道题，先解最优分布](#optimum)
- [03　消掉无法枚举的归一化常数](#cancel)
- [04　反例，优选回答也变少了](#counterexample)
- [05　从词级分数到一对概率](#code)
- [06　离线数据、长度与真实曲线](#evidence)
- [07　动手验收](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

你让模型在正确回答和错误回答之间更偏向前者。训练损失下降了，可自由生成时，答对的题反而变少。这个现象符合 DPO 的数学目标吗？用两条回答的概率就可以构造一个反例，再回到第 9 章的真实记录。

<a name="offline"></a>

## 三条训练路径在哪一步分开

直接偏好优化（Direct Preference Optimization，DPO）的标准输入是一组固定三元组 $`(x,y_w,y_l)`$。$`x`$ 是同一个提示，$`y_w`$ 是优选回答，$`y_l`$ 是拒选回答。两条回答都已经写好。训练时分别计算当前策略和固定参考策略对它们给出的整句对数概率。

在 [RLHF](rlhf.md) 的典型在线流程中，先拟合一个打分器，再让策略生成新回答，拿到奖励后更新。DPO 借助一个带 KL 正则的优化问题，把奖励的作用改写成可以用两份策略概率表达的形式，因此标准离线训练不需要在每一轮都生成新回答，也不用另训一个显式奖励模型。

先别急着背最终公式。它来自三个条件。策略不希望离参考分布太远，偏好可以用奖励差来解释，比较的两个回答共享同一个提示。第三个条件决定了下一步能消掉哪一项。

先看 DPO 这一条路。假设题目是“28 加 37”，优选回答写了 65，拒选回答写了 64。回答已经存好，训练时要重新算的是两份模型各自给这两个答案多大概率。切到 PPO 时多了一步，由策略生成新的回答。图中第三条路 GRPO 会在下一节展开，现在只需注意它给同题采样多次。

<!-- book:widget:paths -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/dpo-1.png">
  <img src="../images/figures/dpo-1.png" width="100%" alt="图 8.3-1　从一对已有回答构造 DPO 损失">
</picture>

**图 8.3-1　从一对已有回答构造 DPO 损失。** 从同一个问题的优选和拒选回答出发，先算两条回答在策略和参考模型下的对数概率，再比较差值。图中这条路径可以直接使用固定偏好数据。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#dpo/offline)
<!-- /book -->

<a name="optimum"></a>

## 固定一道题，先解最优分布

先把一整条回答当成一个结果 y。$`p_y`$ 是它沿前缀逐词条件概率的乘积，所有可选回答的概率之和为 1。下文先固定同一个问题。

为简洁，先在有限回答集合上推导。把提示 $`x`$ 暂时省掉，令 $`p_y`$ 为待求的回答概率，$`q_y`$ 为参考概率，$`r_y`$ 为给定的标量奖励，$`\beta\gt{}0`$。假设候选上 $`q_y\gt{}0`$。给某个回答更高概率会增加它贡献的期望奖励，同时偏离参考有代价。

```math
\max_{p}\ \sum_y p_y r_y-\beta\sum_y p_y\ln\frac{p_y}{q_y},\qquad
\sum_y p_y=1
```

这里的 KL 方向是当前分布到参考分布。它在当前分布下取平均。用拉格朗日乘子 $`\lambda`$ 加入概率和约束。对 $`p_y`$ 求导时，注意 $`p_y\ln p_y`$ 的导数有一个额外的 1。

```math
\mathcal L=\sum_y p_y r_y-\beta\sum_y p_y\ln\frac{p_y}{q_y}
+\lambda\left(\sum_y p_y-1\right)
```

```math
0=r_y-\beta\left(\ln\frac{p_y}{q_y}+1\right)+\lambda
```

解出对数概率比，取指数，所有回答都共享一个尚未确定的常数。

```math
p_y=q_y e^{r_y/\beta}\,e^{\lambda/\beta-1}
```

把左右两边分别对 $`y`$ 求和。左边必须是 1，所以那个常数等于 $`\left(\sum_yq_ye^{r_y/\beta}\right)^{-1}`$。恢复提示条件，得到

```math
Z(x)=\sum_y\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}
```

```math
\pi^*(y\mid x)=\frac{\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}
```

在正概率区间，每一项对 $`p_y`$ 的二阶导数为 $`-\beta/p_y\lt{}0`$，目标严格凹，约束下这个解给出最大值。回答空间极大时还要保证归一化常数有限。参考分布完全不支持的回答不能在有限 KL 代价下随意赋予正概率。

$`p\ln(p/q)=p\ln p-p\ln q`$ 对 p 求导得 $`\ln(p/q)+1`$。给约束加 $`\lambda(\sum p-1)`$ 后，驻点满足 $`r-\beta[\ln(p/q)+1]+\lambda=0`$。取指数后公共倍数由归一化决定。

手算一下。两个回答的参考概率均为 0.5，奖励分别为 $`\ln 3`$ 和 0，$`\beta=1`$。未归一化的权重是 1.5 和 0.5，总和 2，最优分布为 $`(0.75,0.25)`$。增大 $`\beta`$ 会减弱给定奖励差引起的倾斜。

<a name="cancel"></a>

## 消掉无法枚举的归一化常数

把最优策略表达式取对数，再移项。

固定问题时 $`r_y=\beta\ln(p_y/q_y)+\beta\ln Z(x)`$。两回答相减，难以枚举的整句归一项抵消。若问题不同，两个 Z 通常不同。

```math
r(x,y)=\beta\ln\frac{\pi^*(y\mid x)}{\pi_{\rm ref}(y\mid x)}
+\beta\ln Z(x)
```

同一道题的两个回答共享最后一项。在 [Bradley–Terry 模型](rlhf.md#bt) 中胜率只看奖励差。用可训练的 $`\pi_\theta`$ 代替希望拟合的最优策略，并定义相对于参考的增量 $`u_\theta(x,y)`$。

```math
u_\theta(x,y)=\log\pi_\theta(y\mid x)-\log\pi_{\rm ref}(y\mid x)
```

```math
m=\beta\left[u_\theta(x,y_w)-u_\theta(x,y_l)\right],\qquad
L_{\rm DPO}=-\mathbb E\ln\sigma(m)
```

$`m`$ 是带系数的偏好间隔，也称 margin。$`\sigma(m)`$ 表示在这对回答之间模型隐含的偏好胜率。它与「直接从语言模型生成优选回答的概率」不是同一个事件。若两个提示不同，归一化常数无法直接抵消，这个偏好对就失去了上面的依据。

把 $`\ell_w,\ell_l`$ 记为当前两条回答的对数概率，参考项固定。对单对损失沿 $`m`$ 求导，再乘内层系数。

$`1-\sigma(m)=e^{-m}/(1+e^{-m})=\sigma(-m)`$，所以 $`-\ln\sigma(m)`$ 对间隔的导数为 $`-\sigma(-m)`$。

```math
\frac{\partial L}{\partial\ell_w}=-\beta\sigma(-m),\qquad
\frac{\partial L}{\partial\ell_l}=+\beta\sigma(-m)
```

当模型和参考完全相同时，$`m=0`$、损失是 $`\ln2`$，两项导数的幅度却都是 $`\beta/2`$。因此起点损失固定不意味着模型没法更新。对于已经很有把握的正确偏好，梯度会变小。

<a name="counterexample"></a>

## 反例，优选回答也变少了

设参考给优选和拒选的整句概率分别为 0.2 和 0.1。当前策略给 0.1 和 0.025。另有大量其他可能的回答，所以这一对概率无须加起来等于 1。模型把未列出的概率质量从 0.7 增加到了 0.875。

```math
u_w=\ln 0.5,\qquad u_l=\ln 0.25
```

取 $`\beta=1`$，间隔为 $`\ln 0.5-\ln 0.25=\ln2`$，偏好模型给优选项的二选一概率为 $`2/3`$，损失约 0.4055，比初始的 0.6931 小。优选回答的概率却从 0.2 降到了 0.1。

对照上下两条，箭头左边是参考策略，右边是当前策略。原来优选与拒选的概率比为 $`0.2/0.1=2`$，现在为 $`0.1/0.025=4`$。图下方的 $`66.7\%`$ 比较的只有这两个回答。若从整个词表逐词生成，得到这条特定优选回答的概率仍然只有 $`10\%`$。

<!-- book:widget:margin -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/dpo-2.png">
  <img src="../images/figures/dpo-2.png" width="100%" alt="图 8.3-2　两条回答的概率都下降，偏好间隔仍可能增大">
</picture>

**图 8.3-2　两条回答的概率都下降，偏好间隔仍可能增大。** 优选回答从 0.2 降到 0.1，拒选回答从 0.1 降到 0.025。前者减半，后者只剩四分之一。两者的概率比从 2 升到 4，所以偏好损失可以下降。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#dpo/counterexample)
<!-- /book -->

点“回到参考策略”，两条概率都回到起点。相对参考的间隔为 0，二选一概率回到一半，损失回到 $`\ln2`$。这里让优选项代表唯一正确的完整回答，才能把它的生成概率直接当成这道题的答对概率。

为什么刚才对 $`\ell_w`$ 的偏导鼓励它升高，实际两条却都能下降？两项是同一个网络给出的函数，共享前缀和参数，还和词表里的其他候选争夺概率。沿参数梯度更新时，改变的是整个分布。设 $`g_w=\nabla_\theta\ell_w`$、$`g_l=\nabla_\theta\ell_l`$，一小步更新方向正比于 $`g_w-g_l`$。这一步导致 $`\ell_w`$ 的一阶变化正比于

记优劣两句的对数概率梯度为 u、v。下降方向正比于 $`u-v`$，沿它优选分数的一阶变化正比于 $`\|u\|^2-u^\top v`$。若 $`v=2u`$，差距改善，优选自身却下降。

```math
g_w^\top(g_w-g_l)=\lVert g_w\rVert^2-g_w^\top g_l
```

若两者同向且 $`g_l`$ 足够大，右边可以小于 0。例如一维局部导数分别为 1 和 2，更新方向为 −1，优选量减少 1 份，拒选量减少 2 份，间隔却扩大了 1 份。再考虑小批中的其他样本，更不能靠一个偏导断言两条概率各自提升多少。

<a name="code"></a>

## 从词级分数到一对概率

语言模型用自回归分解把一个回答写成若干个条件概率的乘积。取对数后，对回答和约定的结束词求和。提示词可以作为条件，不能混入回答的有效词数。

```math
\ell(x,y)=\sum_{t=1}^{|y|}\log \pi(y_t\mid x,y_{\lt{}t})
```

| 计算 | 形状 | 容易出错的地方 |
|---|---|---|
| 每题两条回答并入批轴 | $`[2B,T,V]`$ | 排列为题 1 胜、题 1 负、题 2 胜、题 2 负 |
| 按真实词编号抽取 | $`[2B,T-1]`$ | 分数与标签错开一位 |
| 掩码后沿时间求和 | $`[2B]`$ | 删去提示与填充，保留所需结束词 |
| 恢复每题两列 | $`[B,2]`$ | 第一列必须始终对应优选 |

调用 [SFT 中的 sequence_logp](sft.md#code) 完成前三步。下面的函数只关心最后这两列。调用前若先堆了全部优选再堆全部拒选，直接 `reshape(B,2)` 就会给不同题配对，应改用按列堆叠。

`[w1,w2,l1,l2]` 直接重排成两行会把两个优选放在一起。先分开两组，再 `torch.stack([win,lose],dim=1)`，每行才是同题两答。

<!-- book:code:dpo -->
<a name="code-dpo"></a>

[查看源文件 `dpo.py`](../../labs/solutions/dpo.py)

```python
"""8.3 每一行按优选、拒选顺序存放两条回答的总对数概率。"""
import torch
from torch.nn import functional as F


def dpo_loss(policy, reference, beta):
    """两张 [B,2] 的表，冻结参照。返回损失均值和带 beta 的逐题间隔。"""
    if policy.shape != reference.shape or policy.ndim != 2 or policy.shape[-1] != 2:
        raise ValueError("每题要有成对的回答")
    if beta <= 0:
        raise ValueError("beta 必须为正")
    relative = policy - reference.detach()
    margin = beta * (relative[:, 0] - relative[:, 1])
    return -F.logsigmoid(margin).mean(), margin.detach()
```

**预期输出 · 仅定义，不打印**

策略和参照模型对每个回答给出的对数概率完全相同时，dpo_loss 返回约 0.693 的平均损失，每道题的偏好间隔都是 0。
<!-- /book -->

`reference.detach()` 防止错误地更新参考模型。训练时还要确保参考分布稳定，例如关闭其随机失活、冻结参数。若共享同一个基础模型并切换适配器，关掉适配器是否恰好恢复你需要的 SFT 参考，也要用固定前缀复核。

用于记录的 `margin.detach()` 不再传梯度。此前用原 margin 算出的 loss 仍保留求导路径。若在算损失前就切断，训练信号也会丢失。

<a name="evidence"></a>

## 离线数据、长度与真实曲线

标准 DPO 对已给定的数据对学习。若模型开始生成数据集中从未比较过的另一类回答，离线损失很少直接约束它。参考项能改变比较基准，无法保证覆盖所有失误。记录拒选的来源与难度，保留一份提示隔离的生成评估集。

整句对数概率是多项之和，长回答有更多贡献项。不应据此断言 DPO 必然偏长或必然偏短，因为参考项和数据偏好也参与比较。把平均词级值替换总和会改变目标。先按优选与拒选的长度差分桶，再用近等长或交换长度偏好的对照检查。

整句对数概率是各词对数概率之和。除以长度得到每词平均值，取指数是几何平均，已改变原始偏好目标。

在 [第 9 章的实测](alignment.md) 中，种子 314159 的 250 道验证题上，平均间隔从 0 增至 0.7593，其中 152 对两条对数概率一起下降且间隔上升。同一批问题的自由生成全对率从 79.6% 下降到 55.6%。这是短算术任务和所选负例构造下的记录。验证集保存了聚合统计，另有独立测试集逐题输出。

<a name="practice"></a>

## 动手验收

网页题输入整句概率，先用手算反例核对。练习包则直接处理对数概率，补 `labs/unit/dpo.py` 并运行 `python -m labs.check dpo`。把两列同时交换，间隔应该反号。把参考设为当前策略的独立副本，初始损失应是 $`\ln2`$。最后在不看公式的情况下解释为什么不同问题的两条回答不能任意配对。

核对 `[B,2]` 时固定一行，分别看优选列和拒选列。关于这两个对数概率的导数相反，不等于它们对共享参数的梯度互相抵消。

先算间隔 m，再代 `x = -m` 到 `max(x,0)+log(1 + exp(-abs(x)))`。网页输入概率，要先取对数。本地若已经给对数概率，不再取一次。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 同题相减时为什么不必显式计算所有回答上的归一化常数？**

- A. 因为词表只有两项
- B. 它只依赖提示，两个回答共享
- C. 它永远等于 1

<details>
<summary>核对答案与理由</summary>

**B**　每个提示自己的常数可以不同。同一题的奖励做差才能消去。

</details>

**2. 优选和拒选的概率都下降，DPO 损失仍可能降低吗？**

- A. 可以，拒选按比例降得更多
- B. 绝不可能
- C. 只有 β 为零时

<details>
<summary>核对答案与理由</summary>

**A**　损失比较相对参考的对数赔率差，其他回答还可以吸收概率质量。

</details>

**3. 初始化时策略与参考完全相同，β 为正。下面哪个成立？**

- A. 损失为零
- B. 所有偏导为零
- C. 损失为 ln 2，分数偏导通常不为零

<details>
<summary>核对答案与理由</summary>

**C**　间隔为零，胜率为一半。对优选对数概率的偏导恰好是 −β/2。

</details>
<!-- /book -->

在练习包中运行 `python -m labs.gradients dpo`，[对照两条回答的导数](../guide/setup.md#gradients)。间隔为 $`\ln 2`$ 时，优选与拒选两列对应的梯度应当等大反向。想一想，这是否也保证更新后优选的实际概率会上升？

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-dpo"></a>

#### 单对偏好损失

p 与 ref 各含两个正数，按胜者、败者顺序给出当前策略与参考策略的整句概率。beta 为正。返回一对回答的 DPO 损失，使用自然对数。

- p · 当前策略的 [优选概率, 拒选概率]
- ref · 参考策略的同一对正概率
- beta · 正系数

稳定计算的单对 DPO 损失。

```python
import math

def solve(p, ref, beta):
    # 先各自比较优选和拒选的对数概率差。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#dpo/ide/dpo)

**对数优势增加**

输入　`[[0.3,0.05],[0.2,0.1],1]`

输出　`0.287682072`

先各自比较优选和拒选的对数概率差。

<details>
<summary>逐步提示</summary>

1. 先各自比较优选和拒选的对数概率差。
2. 减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**对数优势增加**

```json
{"input":[[0.3,0.05],[0.2,0.1],1],"expected":0.287682072}
```

先各自比较优选和拒选的对数概率差。

**相同策略**

```json
{"input":[[0.2,0.1],[0.2,0.1],0.25],"expected":0.693147181}
```

减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。

**反向偏好**

```json
{"input":[[0.1,0.2],[0.2,0.1],0.5],"expected":1.098612289}
```

减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。

**两项都下降**

```json
{"input":[[0.1,0.025],[0.2,0.1],1],"expected":0.4054651081081644}
```

相对赔率从 2 增至 4，仍会降低损失。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(p, ref, beta):
    gain = [math.log(a)-math.log(b) for a,b in zip(p,ref)]
    x = -beta*(gain[0]-gain[1])
    return max(x,0)+math.log(1+math.exp(-abs(x)))
```

</details>

**完整手写任务**　补全 [labs/unit/dpo.py](../../labs/unit/dpo.py)，从 仓库或练习包根目录运行 `python -m labs.check dpo`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Direct Preference Optimization，第 4 节与附录](https://arxiv.org/abs/2305.18290) 用于带 KL 的目标、最优分布和偏好似然。
- [TRL 的 DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) 用于核对偏好数据列、参考模型与监控量。练习采用标准 Sigmoid 损失。
- [SimPO](https://arxiv.org/abs/2405.14734) 作为长度归一化和不同奖励定义的对照阅读。上面的数值反例和梯度内积分析可以独立复算。

<!-- book:footer -->
---

← 上一节 [8.2 奖励模型与 RLHF](rlhf.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.4 GRPO 与可验证奖励](grpo.md) →
<!-- /book -->

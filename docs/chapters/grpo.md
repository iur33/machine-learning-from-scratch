# 8.4　GRPO 与可验证奖励

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-grpo)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#grpo)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#grpo/ide)

建议先读　[8.1 从 TRPO 到 PPO](ppo.md)　·　[8.2 奖励模型与 RLHF](rlhf.md)

<details>
<summary>本节目录</summary>

- [01　分组来自问题，顺序不能乱](#group)
- [02　手算组内优势](#advantage)
- [03　组均值和普通基线的区别](#dependence)
- [04　一条回答的分数怎样走到每个词](#loss)
- [05　旧策略和参考策略各用一次](#kl)
- [06　读懂实现里的掩码与两次平均](#code)
- [07　动手验收](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

同一道题让模型写四次，一次对、三次错。如果没有训练一个网络来预测「这题通常能得多少分」，能否直接用这四次结果互相比较？组相对策略优化（GRPO）把这个想法接到 PPO 的裁剪目标上。我们会算出每条回答比组内平均高多少，再看这个差值怎样分配给回答里的每一个词。

<a name="group"></a>

## 分组来自问题，顺序不能乱

每个生成词对应一次动作。短回答补到相同长度 T，补位没有动作。只在回答结束时评一次分叫结果监督，组内比较时每条回答先只有一个分数。

在 [Actor-Critic](gae.md) 中，评论家给每个状态一个价值估计。如果只在整条回答结束后才判分，可以为同一个提示抽多条回答，用它们的相对表现构造优势。这样能省去单独的学习型价值模型，但每个问题要生成多条回答。生成开销、参考策略和训练状态依然在。

设一批有 $`B`$ 个问题，每题从旧策略独立采 $`G`$ 条回答，最多保留 $`T`$ 个生成动作。本节采用结果监督，每条回答先得到一个标量 $`R_{bi}`$。奖励既可以由学来的模型产生，也可以由程序检查。后者常称为使用可验证奖励的强化学习（RLVR）。这描述的是奖励来源，GRPO 则是一种更新策略的算法。

先做一次下标检查。有甲、乙两题，每题独立抽四次。要把奖励向量直接恢复成两行四列 $`[2,4]`$，就应把同题的四条放在一起。

| 怎样复制 | 展平后的顺序 | 直接恢复两行后 |
|---|---|---|
| 每题连续复制四份 | 甲甲甲甲 乙乙乙乙 | 每行同题 |
| 整批重复四遍 | 甲乙甲乙 甲乙甲乙 | 行内混题 |

两者的形状完全相同。若甲题本来简单、乙题很难，混组后你可能奖励了抽到简单题的回答。用提示编号测试分组，再拿每题全同分、两题均值相差很大的输入做第二层检查。

甲题全得 1、乙题全得 0，各自减去本组均值后都为零。若把甲乙交替混进同一行，就会错误地产生正负优势。先打印问题编号再重排。

<a name="advantage"></a>

## 手算组内优势

对每个问题独立计算组均值和标准差。这里把本组看到的 $`G`$ 个数当作全体，方差分母用 $`G`$。有的实现用 $`G-1`$，小组时差别不小。$`\epsilon_s`$ 是防止除零的小量，与策略裁剪宽度无关。

```math
\mu_b=\frac1G\sum_i R_{bi},\qquad
s_b=\sqrt{\frac1G\sum_i(R_{bi}-\mu_b)^2}
```

```math
\hat A_{bi}=\frac{R_{bi}-\mu_b}{s_b+\epsilon_s}
```

单独取出甲题的四条回答，依次记为 A、B、C、D。若只有 A 答对，奖励就是 $`[1,0,0,0]`$，均值 0.25。中心化后为 $`[0.75,-0.25,-0.25,-0.25]`$。平方和为 $`0.5625+3\times0.0625=0.75`$，除以 4 得 $`0.1875`$，标准差为 $`\sqrt3/4`$。忽略很小的稳定项，得到

```math
\hat A=\left[\sqrt3,-\frac1{\sqrt3},-\frac1{\sqrt3},-\frac1{\sqrt3}\right]
```

四项和为零。因此若每个动作的概率比初始为 1，先按每条回答平均再对四条取平均，策略收益的**数值**会接近零。梯度却是四条不同回答的得分梯度乘各自优势再求和，不会因系数相加为零就必然抵消。

优势是乘在对数概率梯度 $`\nabla\ln\pi`$ 上的权重。若一组回答全同分，奖励项没有方向，其他正则项仍可能有梯度。

取第二组 $`[1,1,1,1]`$，每条优势都为 0。全错组也是如此。全对说明可能已经掌握，全错说明可能还没探索到有效答案。两者都没有组内排序信息，应该结合平均奖励与各类同分组占比看。若还有 KL 惩罚或其他训练项，总梯度仍可非零。

<a name="dependence"></a>

## 组均值和普通基线的区别

[策略梯度](pg.md#baseline) 中减掉一个不依赖当前动作的基线，平均方向不变。此处的组均值含有这条回答自己的奖励。暂时只做中心化，取同题条件下独立同分布的回答，记 $`h_i=\nabla\log\pi(y_i\mid x)`$。

```math
R_i-\bar R=\left(1-\frac1G\right)R_i-\frac1G\sum_{j\ne i}R_j
```

由于 $`j\ne i`$ 时其他回答与 $`h_i`$ 条件独立，且 $`\mathbb E[h_i\mid x]=0`$，乘上 $`h_i`$ 再取期望，有

```math
\mathbb E[(R_i-\bar R)h_i\mid x]
=\left(1-\frac1G\right)\mathbb E[R_i h_i\mid x]
```

若改用其余 $`G-1`$ 条的平均作基线，这个常数缩小因子就消失。再除以本组随机标准差时，权重也会随这条回答变化。因而不能仅凭「减去基线」就声称标准化后的 GRPO 是原始策略梯度的无偏估计。上面的推导只针对同策略、未裁剪、未按回答长度加权的比较。

给定问题独立抽 G 次，记 $`h_i=\nabla\ln\pi(y_i\mid x)`$。因 $`\mathbb E h_i=0`$，当 $`j\ne i`$ 时 $`\mathbb E[h_iR_j]=0`$。均值中仍含自身，故 $`\mathbb E[h_i(R_i-\bar R)]=(1-1/G)\mathbb E[h_iR_i]`$。再除随机标准差后不能照搬。

<a name="loss"></a>

## 一条回答的分数怎样走到每个词

对第 $`b`$ 个问题、第 $`i`$ 条回答的第 $`t`$ 个动作，固定同一前缀 $`h_{bit}`$ 与已生成词 $`a_{bit}`$。先取当前、旧策略在这个词上的对数概率。结果监督把整条回答的优势广播给其所有有效生成词。没有给每个推理步骤单独打分。

用 $`c_{bit}`$ 表示前缀以区别于梯度 h。坐标 (0,1,2) 取第一题第二条回答第三个词，条件里含提示和该回答的前两个词。

```math
r_{bit}=\exp\left(\ell^\theta_{bit}-\ell^0_{bit}\right),\qquad
\ell^\theta_{bit}=\log\pi_\theta(a_{bit}\mid h_{bit})
```

令 $`f(r,A)`$ 为 [PPO 的较小收益](ppo.md#clip)，令 $`m_{bit}`$ 为有效生成掩码，$`T_{bi}`$ 为该回答有效词数。参考偏离使用逐词的 $`k_{bit}`$，系数 $`\beta\ge0`$。先算每个生成位置的损失。与 PPO 的最大化目标相比，策略收益前面多了一个负号。

```math
u_{bit}=\beta k_{bit}-f(r_{bit},\hat A_{bi})
```

每条回答先对自己的有效词求平均，再对 $`B`$ 道题各自的 $`G`$ 条回答求平均。最小化

```math
L=\frac1{BG}\sum_{b,i}\frac1{T_{bi}}\sum_t m_{bit}\,u_{bit}
```

回到开头的同一道题，四条回答 A、B、C、D 分别长 1、3、2、2 个词元，只有 A 正确。先看奖励和优势两列。再看最右一列，它表示概率比为 1 时，单个词元对策略收益的作用，不含 KL 项。按回答平均，四条各占四分之一，A 唯一的词拿到 $`1.732/4\approx0.4330`$，B 的三个词各拿到 $`-0.57735/(4\times3)\approx-0.0481`$。

逐词取 $`\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A)`$。例如优势负 2、比值 0.5、下界 0.8 时，选负 1.6，不能直接将所有比值替换成裁剪值。

<!-- book:widget:groups -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/grpo-1.png">
  <img src="../images/figures/grpo-1.png" width="100%" alt="图 8.4-1　组内标准化与不同回答长度">
</picture>

**图 8.4-1　组内标准化与不同回答长度。** 四条回答中只有 A 得 1 分。按图中的总体标准差归一化，A 的优势约为 1.732，其余三条约为 −0.577。逐回答平均时，较长的 B 分到每个词元的系数绝对值更小。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#grpo/loss)
<!-- /book -->

点“全部同分”。四条奖励同时变为 0，减去组均值后全为 0，策略项不再给出方向。如果另有 KL 惩罚，它的梯度仍可能存在。接下来先复位。

按这个次序，每条回答贡献一次平均值。在上图把回答 A 的长度从 1 改为 4，保持奖励不变。它的每个词分到的策略系数变为原来的四分之一。切换到整批逐词平均，分母会同时影响其他回答。两种写法的梯度可以不同，甚至总损失符号也可以不同。

| 量 | 形状 | 计算或归约 |
|---|---|---|
| 奖励与优势 | $`B\times G`$ | 每题沿组轴中心化 |
| 当前、旧、参考对数概率 | $`B\times G\times T`$ | 只保留抽中的词 |
| 广播用的优势 | $`B\times G\times1`$ | 同一回答内每词共享 |
| 有效位置 | $`B\times G\times T`$ | 不算提示、填充和结束后的词 |
| 每条损失 | $`B\times G`$ | 先消时间轴，再平均 |

<a name="kl"></a>

## 旧策略和参考策略各用一次

参考策略提供固定锚点，旧策略是采这批数据时的快照，当前策略正在更新。比值分母找旧策略，偏离惩罚找参考策略，起初相同也要分清角色。

| 策略 | 在两次更新之间 | 读哪一项 |
|---|---|---|
| 参考 | 保持冻结 | 偏离基准 |
| 旧 | 同一批次内冻结 | 采样时记录的对数概率 |
| 当前 | 随优化器更新 | 本次前向重算的对数概率 |

概率比的分母由采样策略提供。偏离惩罚则用固定参考。令 $`d=\ell^{\rm ref}-\ell^\theta`$，用 $`k=e^d-1-d`$。若动作从当前策略采样且支持集一致，在固定前缀下它的均值等于 $`D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})`$，证明见 [8.1](ppo.md#code)。

如果只问一次更新反传了什么，固定已采动作，对 $`\ell^\theta`$ 的导数为 $`1-e^d`$。而整个期望的分布本身也随策略变化。对固定样本的这个导数取平均，与对整个 KL 期望求导并不自动相等。旧数据上反复更新时，当前和采样分布更会偏离。

项目分开记录采样时的 `rollout_kl` 与更新中固定样本上的 `surrogate_kl`。前者在生成的前缀上比较旧策略和参考，后者是实际优化中用的代理项。采样采用温度 1 的完整词表。若改为 Top-p 或不同温度，保存旧概率和计算重要性权重时必须考虑实际采样分布。

固定前缀从旧策略采样，要估当前动作分布的期望，可乘 $`\pi_\theta/\pi_{old}`$，前提是旧分布覆盖所需动作。这不会同时纠正前缀访问分布，裁剪后也不再是精确换测度。

<a name="code"></a>

## 读懂实现里的掩码与两次平均

<!-- book:code:grpo -->
<a name="code-grpo"></a>

[查看源文件 `grpo.py`](../../labs/solutions/grpo.py)

```python
"""8.4 提示分组、逐词策略比、回答平均。可切换为整批有效词归约。"""
import torch


def group_advantage(rewards, eps=1e-6):
    """[B,G]，按组总体标准差归一化；全同组返回 0。"""
    a = rewards.detach()
    diff = a - a.mean(1, keepdim=True)
    std = diff.square().mean(1, keepdim=True).sqrt()
    return diff / (std + eps)


def grpo_loss(logp, old, ref, mask, adv, clip=0.2, beta=0.02, token_mean=False):
    """对数概率及掩码为 [B,G,T]，优势为 [B,G]。返回负目标、KL 样本均值和有效裁剪率。"""
    if not mask.any(-1).all():
        raise ValueError("每条回答至少要有一个有效动作")
    gap = (logp - old.detach()).masked_fill(~mask, 0.)
    ratio = gap.exp()
    raw = ratio * adv.detach()[..., None]
    bounded = ratio.clamp(1-clip, 1+clip) * adv.detach()[..., None]
    delta = (ref.detach() - logp).masked_fill(~mask, 0.)
    kl = torch.expm1(delta) - delta
    loss = (beta*kl - torch.minimum(raw, bounded)).masked_fill(~mask, 0.)
    if token_mean:
        out = loss.sum() / mask.sum()
    else:
        out = (loss.sum(-1) / mask.sum(-1)).mean()
    active = ((raw > bounded) & mask).sum() / mask.sum()
    return out, kl.detach().sum() / mask.sum(), active.detach()
```

**预期输出 · 仅定义，不打印**

同一题的两条回答得分为 [[0.,1.]]，group_advantage 返回的优势约为 [[−1,1]]。如果两条回答同分，两个优势都为 0。
<!-- /book -->

`keepdim=True` 保留大小为 1 的组轴，$`[B,G]-[B,1]`$ 才会按题相减。`detach()` 固定奖励、旧策略与参考。`adv[..., None]` 增加时间轴。无效位置在指数运算前清零差值，归约前再把完整的损失项屏蔽。

`adv[...,None]` 保留批次和组，添加长度 1 的词轴。`[B,G,1]` 与 `[B,G,T]` 广播后，同一回答各有效词共用优势。掩掉无效分数后再做指数运算。

第一枚真实结束符是模型主动生成的动作，应按约定计入。若某条回答的生成编号是「数字、结束、补、补」，有效掩码为 $`[1,1,0,0]`$。不能把同一组其他回答也截到这个长度。项目令 `eos.cumsum(-1)-eos` 表示「在我之前出现过多少个结束」，等于零的位置恰好保留到首个结束符。

结束标记 `[0,1,0,0]` 累加得 `[0,1,1,1]`，减去当前标记得此前出现次数 `[0,0,1,1]`。取等于零的位置，保留第一个结束符及其之前的词。

在第 9 章，每轮固定生成 128 条，$`G=4`$ 时有 32 道题，$`G=8`$ 时只有 16 道。两组的总候选数相同，每轮覆盖的提示数不同。因此结果回答的是固定候选预算下如何分配，无法单独归因于组大小。

<a name="practice"></a>

## 动手验收

网页先写按组标准化，稳定约定是用 $`10^{-8}`$ 作为除数下限。PyTorch 实训与项目在标准差上加 $`10^{-6}`$。前者便于手算，后者保留实际训练版本。用极小奖励差就能看到两者的区别。对照时不要把这个差异误判成用了不同的方差公式。

补 `labs/unit/grpo.py`，运行 `python -m labs.check grpo`。检查同分组策略梯度为零、参考策略没有梯度、隐藏的补位极端值不改结果。再把两条长度不同的回答分别按回答和按词归约。下一节会专门分析 [长度、难度与熵](stability.md)。

网页分母为 `max(s,1e-8)`，本地为 `std + 1e-6`。同分时分子均为零，极小非零标准差时两种稳定化会给不同结果。比较前还应统一方差分母。

两条回答长度 1 和 2 时，展平顺序是第一条的真词、填充、第二条的两个真词。第二格梯度应为零，检查时不要删掉它再对下标。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 四条奖励都是 1，设仍有参考惩罚。下列哪项必然为零？**

- A. 总损失
- B. 组内标准化后的策略优势
- C. 参考惩罚

<details>
<summary>核对答案与理由</summary>

**B**　奖励减均值全为零，参考策略仍可能与当前策略不同。

</details>

**2. 两题各三条，直接恢复为 [2,3]。哪种展平顺序正确？**

- A. AAABBB
- B. ABABAB
- C. AABBAB

<details>
<summary>核对答案与理由</summary>

**A**　前 3 项都归到第一组，后 3 项都归到第二组。

</details>

**3. 每轮预算 128 条回答，组大小从 4 提到 8，覆盖的提示数如何变？**

- A. 32 增加到 64
- B. 不变
- C. 32 下降到 16

<details>
<summary>核对答案与理由</summary>

**C**　回答预算固定时组大小翻倍，每轮提示数减半，比较必须披露这个取舍。

</details>
<!-- /book -->

可运行 `python -m labs.gradients grpo` 做[逐词核对](../guide/setup.md#gradients)。两条回答的有效长度分别是 2 和 1。先判断哪一行梯度必须为零，再检查两条回答各自的分母。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-grpo"></a>

#### 每个问题独立标准化

rewards 每行是同一问题的一组奖励。返回同形状的组内优势，每行减均值再除以总体标准差，分母下限为 1e-8。全同分组输出全零。

- rewards · 二维数值表，每行同一题，至少两列

每行一个等长的组内优势列表。

```python
import math

def solve(rewards):
    # 每一行单独求均值与总体标准差。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#grpo/ide/grpo)

**两题独立处理**

输入　`[[[1,0,1,0],[0,0,0,0]]]`

输出　`[[1,-1,1,-1],[0,0,0,0]]`

每一行单独求均值与总体标准差。

<details>
<summary>逐步提示</summary>

1. 每一行单独求均值与总体标准差。
2. 除数下限 1e-8，完全同分时全部填零。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**两题独立处理**

```json
{"input":[[[1,0,1,0],[0,0,0,0]]],"expected":[[1,-1,1,-1],[0,0,0,0]]}
```

每一行单独求均值与总体标准差。

**少数成功**

```json
{"input":[[[1,0,0,0]]],"expected":[[1.732050808,-0.577350269,-0.577350269,-0.577350269]]}
```

除数下限 1e-8，完全同分时全部填零。

**高分与同分**

```json
{"input":[[[5,3],[1,1]]],"expected":[[1,-1],[0,0]]}
```

除数下限 1e-8，完全同分时全部填零。

**负奖励**

```json
{"input":[[[-3,-1],[-4,-4]]],"expected":[[-1,1],[0,0]]}
```

奖励可以为负，仍按组内相对位置计算。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(rewards):
    out = []
    for row in rewards:
        m = sum(row)/len(row)
        s = math.sqrt(sum((x-m)**2 for x in row)/len(row))
        out.append([(x-m)/max(s,1e-8) for x in row])
    return out
```

</details>

**完整手写任务**　补全 [labs/unit/grpo.py](../../labs/unit/grpo.py)，从 仓库或练习包根目录运行 `python -m labs.check grpo`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [DeepSeekMath，第 4.1 节](https://arxiv.org/abs/2402.03300) 是组相对更新、结果监督与参考项的来源。
- [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) 讨论按回答长度和组内标准差加权的后果。
- [TRL 的 GRPOTrainer](https://huggingface.co/docs/trl/en/grpo_trainer) 用于对照多种损失归约和日志口径。这里显式写出自己的选项，不依赖某一版的默认值。

<!-- book:footer -->
---

← 上一节 [8.3 DPO 与偏好数据](dpo.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.5 Dr. GRPO 与 DAPO](stability.md) →
<!-- /book -->

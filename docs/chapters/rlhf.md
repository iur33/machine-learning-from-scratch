# 8.2　从成对偏好到奖励模型与 RLHF

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-rlhf)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#rlhf)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#rlhf/ide)

建议先读　[6.1 SFT 与多轮标签](sft.md)　·　[8.1 从 TRPO 到 PPO](ppo.md)

<details>
<summary>本节目录</summary>

- [01　先拆开三个独立的选择](#what)
- [02　从分差变成胜率](#bt)
- [03　一次比较能教会模型什么](#gradient)
- [04　取出最后一个有效词](#head)
- [05　谁生成、谁评价、谁改变](#actors)
- [06　把整句分数分配给逐词更新](#reward)
- [07　怎么知道模型学到了偏门规则](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

同一个问题有两条回答，评审知道哪条更好，却很难给每条回答打一个跨题可比的绝对分。怎样用这种「二选一」的反馈训练一个能给新回答打分的模型？再看一次训练更新中，有哪几份参数真正改变。

<a name="what"></a>

## 先拆开三个独立的选择

读一种方法时分别问三件事。反馈由人、模型还是规则提供？回答是本轮新采还是固定数据？更新时算分类损失还是策略梯度？例如人类偏好既能训练奖励分类器，也能间接指导在线采样。

| 判断依据 | 奖励模型拟合 | 在线策略更新 |
|---|---|---|
| 信号 | 哪条回答更好 | 采样回答得到的分数 |
| 数据 | 可重复读取的偏好对 | 用采样策略生成的轨迹 |
| 目标 | 提高偏好对分类似然 | 提高期望回报并控制偏离 |

基于人类反馈的强化学习（RLHF）描述反馈和训练的组合。一个常见流程是先用优质示范做 [SFT](sft.md)，再用人类排序训练奖励模型，最后让策略生成新回答、获取奖励并更新。InstructGPT 是这类路线的代表。本节选用 PPO 来说明最后一步。

你需要分别记录三件事。数据从人类比较、可执行规则还是另一个模型来？更新时使用事先固定的回答，还是随当前策略重新采样？优化器得到的是偏好对的分类损失，还是基于采样回报估计的策略梯度？

例如用算术规则打分并进行 GRPO，是可验证奖励的在线学习。对固定的人类排序数据运行标准 DPO，可以直接做偏好优化。不能只凭一个算法名称就推断数据一定由人类标注，或者训练一定需要四份独立大模型。

<a name="bt"></a>

## 从分差变成胜率

对提示 $`x`$ 和候选回答 $`y`$，设奖励模型给出标量 $`r_\phi(x,y)`$。有两个候选 $`a,b`$，Bradley–Terry 模型假设它们的相对胜算满足

```math
\frac{P(a\succ b\mid x)}{P(b\succ a\mid x)}
=\frac{\exp(r_a)}{\exp(r_b)}
```

这里 $`r_a,r_b`$ 分别是两条回答的分数。我们先排除平局，两种互斥选择的概率和为 1。令 $`p=P(a\succ b\mid x)`$，从赔率还原概率。

$`a\succ b`$ 表示 a 更受偏好。取指数把任意实数转成正权重。两边同时加常数时，分子分母都乘相同因子，所以只能从偏好辨别相对分差。

```math
\frac{p}{1-p}=e^{r_a-r_b},\qquad
p=\frac{1}{1+e^{-(r_a-r_b)}}=\sigma(r_a-r_b)
```

这是对人类选择行为的建模假设。给定提示和候选，评审的选择是一个伯努利随机变量，表示离散的胜负。固定模型参数时 $`p`$ 是优选 $`a`$ 的概率。固定已经观察到的比较结果时，把这些概率连乘得到参数的条件似然。

把每对回答重排为胜者 $`y_w`$ 在前、败者 $`y_l`$ 在后，记分差 $`d=r_w-r_l`$。用对数将乘积转为求和，取负得到平均损失。

```math
L_{\rm RM}=-\frac1N\sum_{i=1}^{N}\log\sigma(d_i)
```

可以把它看成「分数差作为 logit、标签恒为 1」的二分类交叉熵。若有平局或同一提示下多人给出矛盾排序，先决定如何保留不确定性，不能把平局随手记成某个位置获胜。同一题派生的许多比较对也不是许多独立问题。

独立偏好对的似然相乘，取负对数后变成 $`\sum_i-\ln\sigma(d_i)`$。二分类交叉熵中若约定优选始终在左边，标签恒为 1，乘 $`1-y`$ 的项就消失。

<a name="gradient"></a>

## 一次比较能教会模型什么

设优选分为 $`\ln3`$，拒选分为 0。胜算为 $`3:1`$，胜率是 0.75，负对数损失为 $`-\ln0.75\approx0.28768`$。把两项都加 100，所有概率完全不变。对同一个提示两条回答都加上任意 $`b(x)`$ 也不改变分差，所以成对偏好本身无法确定每个提示的绝对奖励零点。

对单对样本求导。由 $`\sigma'(d)=\sigma(d)(1-\sigma(d))`$ 得到

$`d=r_w-r_l`$，败者分数增加一单位会让差值减少一单位。故 $`\partial L/\partial r_l=(\sigma(d)-1)(-1)=1-\sigma(d)`$。

```math
\frac{\partial L}{\partial d}
=-\frac{\sigma'(d)}{\sigma(d)}
=\sigma(d)-1
```

```math
\frac{\partial L}{\partial r_w}=-0.25,\qquad
\frac{\partial L}{\partial r_l}=0.25
```

做一次梯度下降，优选得分在局部被推高，拒选得分被压低。这两项只是对两个分数的偏导，分数由同一组参数产生，不能保证模型更新后每条回答都刚好按这个数变化。错误排序越严重，胜率越小，分差越有动力被纠正。

<a name="head"></a>

## 取出最后一个有效词

一种简单的奖励模型用因果语言模型读取完整提示和回答，再从最后一个有效位置取隐藏向量 $`h`$。此时它可以利用前面的全部内容。加一个可训练的线性头，输出一个标量。

因果模型的中间位置看不到右边。取末个有效词才能覆盖完整问答，左右填充时它的下标可能不同，不能一律取最后一列。

| 量 | 形状 | 说明 |
|---|---|---|
| 隐藏状态 $`H`$ | $`B\times T\times D`$ | 每一条序列的每个位置 |
| 有效位置 $`M`$ | $`B\times T`$ | 要求至少有一个符合评分约定的位置 |
| 末位置编号 $`j`$ | $`B`$ | 每条序列各自的最大有效下标 |
| 摘出的表示 | $`B\times D`$ | 每行仅选一个位置 |
| 权重 $`w`$ 与输出 $`r`$ | $`D`$ 和 $`B`$ | 内积消去特征轴 |

```math
j_i=\max\{t:M_{it}=1\},\qquad
r_i=\sum_{d=1}^D H_{i,j_i,d}w_d+b
```

假设两条掩码分别为 $`[0,1,1]`$ 和 $`[1,1,0]`$，有效词数相同，末位置却分别为 2 和 1。`sum(mask)-1` 只对从左对齐、有效词连续的右填充成立。恒取 `[:, -1]` 又会读到第二条的填充。若想要求确实存在回答，可以传「回答区且有效」的掩码，并在构造时明确是否包含回答结束符。

<!-- book:code:rlhf -->
<a name="code-rlhf"></a>

[查看源文件 `rlhf.py`](../../labs/solutions/rlhf.py)

```python
"""8.2 使用最后一个有效位置的表示，输出一个标量偏好分。"""
import torch
from torch.nn import functional as F


def reward_head(hidden, valid, weight, bias):
    """[B,T,D]、[B,T] 布尔有效标记、[D] 和标量。返回 [B]，兼容左右填充，拒绝空行。"""
    if not valid.any(1).all():
        raise ValueError("至少有一条空回答")
    pos = torch.arange(hidden.shape[1], device=hidden.device)
    end = torch.where(valid, pos, -1).max(1).values
    row = torch.arange(len(hidden), device=hidden.device)
    last = hidden[row, end]
    return last @ weight + bias


def pair_loss(chosen, rejected):
    """同一批问题两列分数 [B]，返回选择优选回答的平均负对数似然。"""
    if chosen.shape != rejected.shape or chosen.ndim != 1:
        raise ValueError("期望两条等长的一维分数")
    return -F.logsigmoid(chosen - rejected).mean()
```

**预期输出 · 仅定义，不打印**

输入两条各有 5 个位置的回答，隐藏表示形状为 [2,5,8]。reward_head 找到各自最后一个有效位置，返回形状为 [2] 的两个偏好分。
<!-- /book -->

`where` 将不合格位置变成 −1，再沿时间取最大编号，排除了前面的空白。`hidden[row, end]` 对每个行号配自己的下标。练习中 $`w=(1,2)`$、偏置 $`-1`$，末向量 $`(4,5)`$ 就得到 $`4+10-1=13`$。若用 `nn.Linear(D,1)`，权重实际存成 $`1\times D`$，再只挤掉最后一轴。

两行有效位为 `[0,1,1]` 和 `[1,1,0]`。位置号覆盖无效位后变成 `[-1,1,2]`、`[0,1,-1]`。行最大值为 2、1，分别取第一行下标 2 和第二行下标 1 的向量。

`logsigmoid` 可以直接得到对数胜率。若 $`d=-1000`$，先算 Sigmoid 的浮点值可能变成 0，接着取对数就会得到负无穷。稳定实现利用 $`-\log\sigma(d)={\mathrm{softplus}}(-d)`$，能得到约 1000 的有限损失。

$`-\ln\sigma(d)=\ln(1+e^{-d})=\mathrm{softplus}(-d)`$。当胜者高出 10 分时损失应接近零，用这一点检查符号。

<a name="actors"></a>

## 谁生成、谁评价、谁改变

状态是提示加已生成的前缀，动作是下一个词元。把选中的词接上去就是下一状态。奖励模型常等整条回答结束后才给出一个分数。

四个角色的区别在**输入、输出、更新时间**。奖励模型通常先在比较数据上训练，此时它的参数会更新。进入下游的策略更新阶段，本例把这份打分规则冻结。价值模型则要追踪当前策略能获得的未来回报，需要持续学习。

| 角色 | 读到哪里 | 产生什么 | 在 PPO 更新中 |
|---|---|---|---|
| 策略 $`\pi_\theta`$ | 当前前缀 | 词表分布 | 更新 |
| 参考策略 $`\pi_{\rm ref}`$ | 与策略相同的前缀 | 同一动作的参考对数概率 | 固定 |
| 奖励模型 $`r_\phi`$ | 完整回答 | 对整条回答的评价 | 固定 |
| 评论家 $`V_\psi`$ | 行动之前的前缀 | 从这里继续的预期回报 | 更新 |

还有一个容易误认成第五个常驻模型的量，叫旧策略 $`\pi_0`$。它是生成本批数据时的策略。若已经保存了采样动作的对数概率，计算 PPO 比值并不一定需要同时保留另一份完整参数。参考策略用来衡量偏离初始行为的程度，旧策略只负责界定本轮更新的起点，刷新频率不同。

跟着同一个词走完三步。假设采样时选中它的概率是 0.2，就把这个数的对数存起来。打分时给整条回答计算奖励，再分配到各步。更新时如果策略把这个词的概率改成 0.3，PPO 的分母依然来自刚才保存的 0.2，比值为 1.5。

<!-- book:widget:actors -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/rlhf-1.png">
  <img src="../images/figures/rlhf-1.png" width="100%" alt="图 8.2-1　带价值模型的 RLHF 采样阶段">
</picture>

**图 8.2-1　带价值模型的 RLHF 采样阶段。** 采样时记录旧策略给出的动作概率和当时的价值估计。参考策略用于度量偏离，奖励模型用于评价回答。区分这四种角色有助于判断更新阶段哪些量必须固定。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#rlhf/actors)
<!-- /book -->

试着只看“参考策略”这一行。它可以给同一个词算出另一份概率，用来衡量策略偏离了多少。PPO 的新旧比值用的是采样策略的概率，两份记录负责不同的问题。

<a name="reward"></a>

## 把整句分数分配给逐词更新

假设三个生成动作的当前采样策略相对参考策略的对数概率差为 $`(0.2,-0.1,0.3)`$，整句奖励 1.5，偏离系数 $`\beta=0.1`$。一种常见做法是在采样阶段用固定的逐词奖励塑形，再计算优势。

这里带时间下标的 r 表示该步收到的奖励。PPO 的概率比则是两份策略对同一动作的概率相除，不能直接拿来替换奖励。

```math
r_t=-\beta\left(\ell^{\rm old}_t-\ell^{\rm ref}_t\right)
+\mathbf1[t=T-1]r_\phi(x,y)
```

三个奖励依次是 $`-0.02,0.01,1.47`$。取不折扣总和为 1.46。第二项居然是正的，因为某个具体动作的对数概率比可以为负。按采样策略对动作取期望才得到相应的 KL 散度。把每个样本的负值强制截成零，会改变这个期望。

有些实现把 KL 放进可微损失，而非采样时的固定奖励。两者的梯度路径不同。复现时查清是否同时加了两遍。评论家应拟合所选奖励定义下的回报，不能一边用含惩罚的优势，一边忘了价值目标的尺度发生了变化。

在固定前缀按旧策略采样，$`\mathbb E_{old}[\ln\pi_{old}-\ln\pi_{ref}]=D_{KL}(\pi_{old}\Vert\pi_{ref})`$，因此在奖励中扣掉它。若改成可微的当前策略正则项，梯度路径和价值目标都要重新核对。

<a name="practice"></a>

## 怎么知道模型学到了偏门规则

假设训练数据里胜者常常更长，奖励模型可能把堆字数当作好答案。策略优化会主动搜索能拿高分的写法，放大打分器原本不明显的偏差。留下未用于拟合的比较对，按长度差分组，交换展示顺序，再抽出同内容的精简和冗长版本测试。训练奖励上升而独立偏好胜率下降时，应优先审查打分规则和生成样例。

网页完成成对奖励损失。再补 `labs/unit/rlhf.py`，运行 `python -m labs.check rlhf`。把左右填充互换并把真实隐藏向量一起移动，得分应保持一致。把两条分数同时加一个常数，比较损失也应不变。下一节利用这个平移不变性推导 [DPO](dpo.md)。

先用 `x = bad - good`，再算 `max(x,0) + log(1 + exp(-abs(x)))`。两者相等时是自然对数 2，胜者越高损失越小。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 同题两条回答的分数分别为 ln 3 和 0，第一条获胜概率？**

- A. 0.75
- B. 0.5
- C. 3

<details>
<summary>核对答案与理由</summary>

**A**　胜算是 3 比 1，归一化得到 3/4。

</details>

**2. 左填充标记 [0,1,1]，最后有效位置从零数是多少？**

- A. 0
- B. 1
- C. 2

<details>
<summary>核对答案与理由</summary>

**C**　有效长度减一会给出 1，只有最大有效下标才是 2。

</details>

**3. 新一轮重新生成数据后，哪一项通常应该刷新？**

- A. 固定的 SFT 参考策略
- B. 对应这批数据的旧策略对数概率
- C. 已经冻结的奖励打分规则

<details>
<summary>核对答案与理由</summary>

**B**　旧策略要与实际采样行为一致。参考策略通常跨轮保持固定。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-rlhf"></a>

#### 成对奖励损失

两列分数 good、bad 分别属于每对回答的胜者和败者。返回平均负对数似然。为了避免指数溢出，可用 max(x,0) 加 log(1+exp(-abs(x))) 实现 softplus。

- good · 同题优选回答的奖励
- bad · 按相同顺序排列的拒选奖励

每对胜负偏好的负对数似然均值。

```python
import math

def solve(good, bad):
    # 胜率的 logit 等于优选分减拒选分。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#rlhf/ide/rlhf)

**两个回答同分**

输入　`[[0],[0]]`

输出　`0.693147181`

胜率的 logit 等于优选分减拒选分。

<details>
<summary>逐步提示</summary>

1. 胜率的 logit 等于优选分减拒选分。
2. 对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**两个回答同分**

```json
{"input":[[0],[0]],"expected":0.693147181}
```

胜率的 logit 等于优选分减拒选分。

**极端逆序**

```json
{"input":[[-1000],[0]],"expected":1000}
```

对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。

**配对再平均**

```json
{"input":[[1.0986122886681098,0],[0,0]],"expected":0.4904146265}
```

对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。

**平移不影响胜率**

```json
{"input":[[1001],[1000]],"expected":0.31326168751822286}
```

只使用同题分差。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(good, bad):
    total = 0
    for g,b in zip(good,bad):
        x = b-g
        total += max(0,x) + math.log(1+math.exp(-abs(x)))
    return total/len(good)
```

</details>

**完整手写任务**　补全 [labs/unit/rlhf.py](../../labs/unit/rlhf.py)，从 仓库或练习包根目录运行 `python -m labs.check rlhf`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [InstructGPT，训练方法与附录](https://arxiv.org/abs/2203.02155) 提供示范、偏好排序、奖励拟合与 PPO 训练的实际流程。
- [DPO 原论文，第 3 节](https://arxiv.org/abs/2305.18290) 用于核对 Bradley–Terry 偏好似然、奖励平移和 KL 正则的约定。
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) 讨论代理奖励与更可靠评价分离的现象。本节的长短回答对照是诊断设计。

<!-- book:footer -->
---

← 上一节 [8.1 从 TRPO 到 PPO](ppo.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.3 DPO 与偏好数据](dpo.md) →
<!-- /book -->

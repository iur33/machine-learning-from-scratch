# 8.5　Dr. GRPO、DAPO 与训练稳定性

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-stability)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#stability)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#stability/ide)

建议先读　[8.4 GRPO 与可验证奖励](grpo.md)

<details>
<summary>本节目录</summary>

- [01　同一批数字，三种归约](#length)
- [02　从梯度看回答长度偏差](#dr)
- [03　DAPO 的四项设计分别在管什么](#dapo)
- [04　怎样读熵、裁剪与奖励](#entropy)
- [05　一次只改变一个可解释的因素](#practice)
- [06　参考与阅读建议](#sources)

</details>
<!-- /book -->

两条回答逐词加起来的损失分别是 2 和 −3，第二条比第一条长。按回答平均，批损失为正。按所有有效词平均，批损失却为负。只改了一行求平均的代码，究竟改变了什么？从这两个分母出发，再读后训练论文里的改进项。

<a name="length"></a>

## 同一批数字，三种归约

先把策略裁剪和 KL 都算完，记第 $`i`$ 条回答的第 $`t`$ 个有效词贡献为 $`\ell_{it}`$，有效长度为 $`T_i`$，共有 $`N`$ 条回答，允许的最大生成长度为 $`C`$。归约指把这批数合成一个标量，交给反向传播。

| 回答 | 逐词损失 | 长度 | 求和 | 单条均值 |
|---|---|---:|---:|---:|
| 甲 | $`[2]`$ | 1 | 2 | 2 |
| 乙 | $`[-1,-1,-1]`$ | 3 | −3 | −1 |

**先按每条回答平均。** 每条回答总权重相同。甲的一个词分到 $`1/2`$，乙的每个词只分到 $`1/6`$。

```math
L_{\rm seq}=\frac1N\sum_i\frac1{T_i}\sum_t\ell_{it}
=\frac{2-1}{2}=0.5
```

**按整批有效词平均。** 每个有效词分到 $`1/4`$。乙有三个词，总权重是甲的三倍。

```math
L_{\rm tok}=\frac{\sum_{i,t}\ell_{it}}{\sum_i T_i}
=\frac{2-3}{4}=-0.25
```

**用一个事先约定的长度归一化。** 若 $`C=4`$，每个有效词的系数为 $`1/8`$。没有真的把填充当成训练样本，只是分母固定了。

```math
L_{\rm fixed}=\frac1{NC}\sum_{i,t}\ell_{it}
=\frac{-1}{8}=-0.125
```

对同一批已经抽好的回答，后两种的梯度相差一个整批共同因子，方向相同，跨批次这个比例会变。第一种给不同回答的每个词不同权重，可能改变总梯度方向。上面的标量符号翻转只证明目标数值不同，不能据此推断整个参数空间的梯度恰好反向。

刚才用两条回答比较了总损失。现在回到 [8.4 的四条回答](grpo.md#loss)，看平均方式会怎样改变**每个词元的系数**。这里显示的是策略收益的系数，若把收益取负写成损失，符号也要反过来。

只看同为错误的 B、C、D。它们的优势约为 $`-0.57735`$，长度分别为 3、2、2。按回答平均，B 中每个词分到 $`-0.57735/(4\times3)\approx-0.0481`$，C 和 D 中的每个词分到 $`-0.57735/(4\times2)\approx-0.0722`$。

<!-- book:widget:groups -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/stability-1.png">
  <img src="../images/figures/stability-1.png" width="100%" alt="图 8.5-1　回答长度如何改变每个词元的系数">
</picture>

**图 8.5-1　回答长度如何改变每个词元的系数。** 初始长度为 A 1、B 3、C 2、D 2。B、C、D 的优势相同。逐回答平均时，D 每个词元的系数绝对值是 B 的 1.5 倍。只有把 D 缩短到 1 个词元，才会变成 3 倍。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#stability/length)
<!-- /book -->

先把 D 的长度从 2 改成 1，比较它和 B 的系数绝对值，比例从 1.5 倍变成 3 倍。再复位，切到“逐词元”。四条共有 $`1+3+2+2=8`$ 个词元，B、C、D 的每个词都分到 $`-0.57735/8\approx-0.0722`$。若改选“固定上限 8”，分母是 $`4\times8=32`$，这里的 8 指每条允许的最大长度。

<a name="dr"></a>

## 从梯度看回答长度偏差

先忽略 KL 和裁剪，取初始概率比为 1。令 $`h_{it}=\nabla_\theta\log\pi_\theta(a_{it}\mid s_{it})`$。每条回答共享一份优势 $`\hat A_i`$，则逐回答平均对应的策略下降梯度为

```math
\nabla L_{\rm seq}=-\frac1N\sum_i\frac{\hat A_i}{T_i}\sum_t h_{it}
```

把两条奖励相同、优势相同的回答分别写成 10 个词和 100 个词，后者每个词的直接系数只有前者的十分之一。正优势会让短回答中的单个词得到更强鼓励，负优势会让长错误回答中的单个词受到更弱惩罚。实际影响还取决于不同位置梯度是否同向、重复前缀和裁剪。不能只看长度就预测整条回答的更新幅度。

另一个权重来自组内标准差。四条二元奖励里，一对一错各两条时，中心化优势为 $`\pm0.5`$，标准差 0.5，标准化后为 $`\pm1`$。一条对三条错时，成功样本的中心化奖励是 0.75，除以 $`\sqrt3/4`$ 后变成约 1.732。改变了的不只奖励差，还包括不同题对总体更新的影响。

Dr. GRPO 分析了上述两类权重，在其讨论的目标中移除逐回答长度除法和组内标准差缩放，仍保留组均值基线。统一的固定上限可以作为整体缩放，方便控制数量级。实际库里的 `loss_type` 与 `scale_rewards` 可能是两组开关。阅读配置时分别核对分母和标准化，不能只看方法名。

<a name="dapo"></a>

## DAPO 的四项设计分别在管什么

DAPO 组合了多种改变。只有把它们分开，才能针对自己的训练现象做实验。

**拆开两侧裁剪宽度。** 下界取 $`1-\epsilon_{\rm low}`$，上界取 $`1+\epsilon_{\rm high}`$。一个旧概率为 0.01 的稀有好动作，上界 1.2 时它对应的直接鼓励到概率 0.012 附近就截平了。上界改到 1.3 时，这个位置变为 0.013。改变的是激励范围，实际概率仍可能因其他梯度越界。

**动态采样。** 在二元正确奖励的例子里，全对和全错的组都不给相对优势。采样后保留有对有错的组，并补采直到得到足够多的有效组。设每条独立成功率为 $`p`$，每题生成 $`G`$ 条，抽到混合组的概率为

```math
P_{\rm mixed}=1-p^G-(1-p)^G
```

$`p=0.5,G=4`$ 时约 87.5%。$`p=0.95,G=4`$ 时只有约 18.55%。若每次尝试的成功概率相同且独立，平均要尝试 $`1/0.1855\approx5.39`$ 组才能留下一个。保留率、额外生成预算和难度分布要一起报。多级部分奖励下，「有分差」和「有对有错」又是不同条件。

**按有效词汇总。** DAPO 的逐词目标让长回答里的有效词也按统一权重参与。若一次更新跨多个微批或多张卡，正确的全局均值是所有分子之和除以所有有效词数之和。先将每卡均值平均，只有各卡分母相等时才自动等价。

**超长奖励处理。** 达到上限可能只说明答案还没写完。论文讨论过滤超长回答与靠近上限时逐渐加强的长度惩罚。用一个教学版函数，设上限 100，最后 20 个词为缓冲区，惩罚从 0 线性变到 −1。

```math
c(T)=-\min\left(1,\max\left(0,\frac{T-80}{20}\right)\right)
```

写 70 个词不扣分，写 90 个扣 0.5。把这个函数加到可验证结果前后会改变学习目标。若长答案确实需要更多推理，过早惩罚反而会压制正确解。先检查截断样本，记录实际停止原因，再设计对照。

<a name="entropy"></a>

## 怎样读熵、裁剪与奖励

策略熵描述在一个前缀处，下一个词的概率分布有多分散。设词表大小为 $`V`$，概率为 $`p_v`$。

```math
H(p)=-\sum_{v=1}^V p_v\log p_v
```

二元均匀分布的熵是 $`\ln2\approx0.693`$。变为 $`(0.99,0.01)`$ 时熵约 0.056。若本来只有一个合法的结束符，低熵可能恰好说明模型学会了规则。若训练初期所有问题突然只重复一个错误模板，低熵、重复率上升和正确率不升才共同支持探索不足的判断。

只看每次抽到的词的负对数概率，是熵的一个样本估计。下面的实现保留完整词表分布，先对每个有效位置求精确分类熵，再对位置平均。项目也在采样所经历的前缀上这样记录。不同温度、候选截断、词表和题目难度下的平均值不宜直接横比。

<!-- book:code:stability -->
<a name="code-stability"></a>

[查看源文件 `stability.py`](../../labs/solutions/stability.py)

```python
"""8.5 固定同一批逐词损失，仅改变归约和权重。"""
import torch


def reduce_tokens(token_loss, valid, mode, cap):
    """[N,T] 损失与布尔掩码。mode 选 sequence、token 或 constant，cap 为统一答案长度上限。"""
    lengths = valid.sum(1)
    if (lengths == 0).any() or (lengths > cap).any():
        raise ValueError("检查有效回答长度和上限")
    rows = token_loss.masked_fill(~valid, 0.).sum(1)
    if mode == 'sequence':
        return (rows / lengths).mean()
    if mode == 'token':
        return rows.sum() / lengths.sum()
    if mode == 'constant':
        return rows.sum() / (len(rows)*cap)
    raise ValueError("未知的归约方式")


def policy_entropy(logits, valid):
    """logits[N,T,V] 取有限值，valid[N,T]。先沿词表计算每个前缀的熵，再平均有效位置。"""
    if not valid.any():
        raise ValueError("没有有效词")
    logp = logits[valid].log_softmax(-1)
    return -(logp.exp() * logp).sum(-1).mean()
```

**预期输出 · 仅定义，不打印**

把 [2] 和 [0,0,0] 补齐到 3 列，用布尔掩码排除第一行末尾的两个填充位置。令 cap=3，reduce_tokens 按回答平均得到 1，按全部有效词元平均得到 0.5。
<!-- /book -->

`token_loss` 和 `valid` 都是 $`[N,T]`$，`lengths` 为 $`[N]`$。完整熵输入 $`[N,T,V]`$，布尔选择后为「有效词数 × 词表宽」。练习假设所有分数有限。生产环境若把被禁用的词设成负无穷，要按极限将 $`0\log 0`$ 处理为 0，避免与掩码相乘后留下非数。

<a name="practice"></a>

## 一次只改变一个可解释的因素

拿到「平均奖励上升、验证正确率不升」的曲线，先随机抽一批输出，逐项复算格式分、过程分和最终答案分。若大部分提升来自格式，先对照严格全对率。若平均长度也变了，检查停止词和截断比例。把重复骗过评分器的捷径称为奖励投机，需要有具体输出和打分规则作证，单凭两条曲线分离还不能下结论。

网页题计算三种平均。补 `labs/unit/stability.py` 后运行 `python -m labs.check stability`，再把同一批样本按长短分开成两个微批。分子与分母分别合并，应能恢复原来的逐词损失。若只改平均方式就宣称复现了整篇 DAPO，检查还有哪三项设计没有运行。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 两条损失和为 2、−3，长度为 1、3。整批按有效词平均是多少？**

- A. 0.5
- B. −0.25
- C. −0.125

<details>
<summary>核对答案与理由</summary>

**B**　总和是 −1，实际有效词数为 4。固定上限 4 才会得到 −0.125。

</details>

**2. 独立二元奖励，每条成功率 0.5，组大小 4。有对有错的概率是多少？**

- A. 87.5%
- B. 50%
- C. 100%

<details>
<summary>核对答案与理由</summary>

**A**　去掉四个全对和四个全错两种情形，各占 1/16。

</details>

**3. 只有一个合法词的结尾位置熵很低，能直接判断发生熵坍塌吗？**

- A. 一定发生了
- B. 只要低于 0.1 就能
- C. 不能，还要看其他位置、正确性和重复率

<details>
<summary>核对答案与理由</summary>

**C**　确定性的正确格式也会导致低熵。诊断需要更多独立观测。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-stability"></a>

#### 比较三种平均

给出每条回答的逐词损失总和 sums、有效长度 lens 和固定长度上限 cap。返回每条先平均再等权、全批有效词等权、按回答数乘固定上限作分母的三项结果。

- sums · 每条回答的标量损失之和
- lens · 每条的正整数长度
- cap · 统一正上限，不小于任何长度

依次为 [逐回答, 逐词元, 固定分母]。

```python
def solve(sums, lens, cap):
    # 先确认每个数已经是总和，不要再乘一次长度。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#stability/ide/stability)

**平均方向相反**

输入　`[[2,-3],[1,3],4]`

输出　`[0.5,-0.25,-0.125]`

第二条包含 3 个负贡献。

<details>
<summary>逐步提示</summary>

1. 先确认每个数已经是总和，不要再乘一次长度。
2. 全批逐词平均要用全批损失和除以总有效长度。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**平均方向相反**

```json
{"input":[[2,-3],[1,3],4],"expected":[0.5,-0.25,-0.125]}
```

第二条包含 3 个负贡献。

**等长且到上限**

```json
{"input":[[2,6],[2,2],2],"expected":[2,2,2]}
```

三种平均现在应该相同。

**单条未到上限**

```json
{"input":[[3],[2],6],"expected":[1.5,1.5,0.5]}
```

第三项的分母使用固定值。

**同均值不同长度**

```json
{"input":[[1,5],[1,5],5],"expected":[1,1,0.6]}
```

逐条平均在这个例子恰好相同。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(sums, lens, cap):
    n = len(sums)
    return [sum(x/t for x,t in zip(sums,lens))/n,
            sum(sums)/sum(lens), sum(sums)/(n*cap)]
```

</details>

**完整手写任务**　补全 [labs/unit/stability.py](../../labs/unit/stability.py)，从 仓库或练习包根目录运行 `python -m labs.check stability`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Understanding R1-Zero-Like Training，第 3 节](https://arxiv.org/abs/2503.20783) 用于分析回答长度和题目标准差造成的不同权重。
- [DAPO 原论文，第 3 节](https://arxiv.org/abs/2503.14476) 用于拆开裁剪、动态采样、逐词目标与超长处理。上限 100 的函数是便于手算的示例。
- [TRL 的 GRPO 配置与计算说明](https://huggingface.co/docs/trl/en/grpo_trainer) 用于对照归约选项和奖励缩放。第 9 章的主实验只比较了组大小，未运行整套 Dr. GRPO 或 DAPO。

<!-- book:footer -->
---

← 上一节 [8.4 GRPO 与可验证奖励](grpo.md)　·　[全书目录](../../README.md#contents)　·　下一节 [8.6 数据与评测](evaluation.md) →
<!-- /book -->

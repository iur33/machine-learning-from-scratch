# 8.6　训练数据、pass@k 与可信评测

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 8 章　后训练与对齐](../../README.md#chapter-8)　·　[代码](#code-evaluation)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#evaluation)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#evaluation/ide)

建议先读　[1.5 分类评估与数据泄漏](metric.md)　·　[8.4 GRPO 与可验证奖励](grpo.md)

<details>
<summary>本节目录</summary>

- [01　先分题，再做改写与偏好对](#data)
- [02　配比写的是题数、回答数还是词数](#mix)
- [03　一个正确率背后的四种问题](#metrics)
- [04　从有限的候选估计 pass@k](#pass)
- [05　代码怎样避开大阶乘](#code)
- [06　同一道题前后变化，怎样报不确定性](#paired)
- [07　模型裁判的偏差怎样排查](#judge)
- [08　动手验收](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

两份报告分别写「正确率 70%」和「五次里至少对一次 85%」。你手里只有一次生成机会，能否据此选第二个模型？先确定一次试验的单位、可以尝试几次、谁来选答案，再决定用什么指标。

<a name="data"></a>

## 先分题，再做改写与偏好对

一条原题可以改写为多种措辞，同一份正确推导也能制造很多不同的错误回答。如果先扩增，再按行随机划分，验证集可能只是训练题换了个顺序。划分的基本单位应当对应你想检验的泛化能力。

| 目标 | 应考虑共用一个组的样本 | 仅按行划分的风险 |
|---|---|---|
| 跨题泛化 | 同一道题的原文、翻译、改写与各候选 | 记住题目和答案 |
| 跨文档检索 | 同源文档、切片与衍生问答 | 见过近似原文 |
| 跨会话或主体泛化 | 同一来源的连续会话记录 | 依靠身份或模板记忆 |
| 两位加法 | 同一无序操作数对 | 交换操作数就得到同一道题 |

对第 9 章的加法数据，组键为 $`(\min(a,b),\max(a,b))`$。有 100 个数，每个数都能和自己相加。不同数对有 $`\binom{100}{2}=4950`$ 个，相同数对有 100 个，共 5050 组。先按组划分，再为规定用途生成示范、偏好对和采样提示。

这能防止相同操作数对跨集合出现。训练和测试仍然共享十进制加法规则以及长度格式，因此只能衡量相同任务中的新组合。要声称模型能处理更长算式，需要另外设计跨位数或跨进位次数测试。

<a name="mix"></a>

## 配比写的是题数、回答数还是词数

某轮取 80 道短题、20 道长题。每题一条回答，短题平均 50 个目标词，长题平均 500 个。按题算长题占 20%，按有效词算却有

```math
\frac{20\times500}{80\times50+20\times500}
=\frac{10000}{14000}\approx71.43\%
```

若目标按词平均，长题得到较大的总系数。若每条回答先平均，每题总系数相同，但每个词的权重不同。若每题还要生成不同数量的候选，题、回答和词三种计数更会分离。配比至少记录抽样单位、是否放回、每源题量、有效词数以及损失分母。

偏好数据还要检查候选由什么模型产生、是否固定在某个版本、优选排在第几个位置、是否存在相同内容却互相矛盾的标签。过滤过程中只使用训练信息来设阈值，再在验证集上比较方案。看到测试分数后调整过的方案需要新的独立评价，不能继续把同一份数据当成未见测试。

<a name="metrics"></a>

## 一个正确率背后的四种问题

设给定题目 $`x`$，按照明确的解码配置抽一个回答，严格判分器返回 $`Z\in\{0,1\}`$。在这道题上，单次成功概率为 $`p_x=P(Z=1\mid x)`$。策略、温度、停止条件、判分规则都包含在这次试验的定义里。

- 贪心全对率使用每步最高分的词，在固定环境下一题产生一个结果。
- 抽样的平均准确率先计算每题成功比例，再对题求平均。每题候选数不同时，直接混池会偏向生成次数多的题。
- pass@k 衡量给定 $`k`$ 次机会，候选里至少存在一次成功的概率。
- 最佳候选选择的实际准确率还取决于可用的选择器。若奖励模型挑中了错误回答，候选里有正确答案也没有用。

假设某题每次独立采样且成功率固定为 $`p`$，连续 $`k`$ 次失败的概率为 $`(1-p)^k`$，因此理论命中率为 $`1-(1-p)^k`$。不能先把所有题的成功率求平均再代入。举例，一题必对、一题必错，两次机会的平均命中率仍为 0.5，把总体平均 0.5 代入却得到 0.75。

<a name="pass"></a>

## 从有限的候选估计 pass@k

已经有某题的 $`n`$ 条独立候选，其中 $`c`$ 条对。我们不知道真实的 $`p`$。如果随机从现有的 $`n`$ 个位置里不放回抽 $`k`$ 个，所有子集有 $`\binom nk`$ 种。全错的子集只从 $`n-c`$ 个错误位置里取，有 $`\binom{n-c}k`$ 种。因此

```math
\widehat{{\mathrm{pass@}}k}
=1-\frac{\binom{n-c}{k}}{\binom nk}
```

$`n=5,c=2,k=2`$ 时，一共有 10 对，其中 3 对两个都错，于是估计值是 0.7。若把 $`2/5`$ 直接当成真实成功率并有放回抽两次，会得到 0.64。两数回答不同的问题。

把五个符号当成已经生成的五条候选。两个对号是正确答案的位置，三个叉号是错误答案的位置。第一次抽错以后，若不放回，池子里只剩四个位置、两个错误。若放回，下次仍从五个位置里挑。

<!-- book:widget:passk -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/evaluation-1.png">
  <img src="../images/figures/evaluation-1.png" width="100%" alt="图 8.6-1　从五条候选里不放回地选两条">
</picture>

**图 8.6-1　从五条候选里不放回地选两条。** 五条里有三条错误。两次都抽错的概率是 3/5 × 2/4 = 0.3，因此至少答对一次的概率为 0.7。若每次抽完都放回，命中率只有 0.64。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#evaluation/pass)
<!-- /book -->

只把抽取数 $`k`$ 从 2 改成 4。因为整个池子里只有 3 个错误，不放回抽 4 个必能命中。有放回时却可能重复抽到同一个错误。

为什么第一种在独立同分布生成下能估计理论命中率？把每个大小为 $`k`$ 的下标子集对应的「至少一条正确」写成指示变量。无条件看，每个子集都是 $`k`$ 次独立生成，期望为 $`1-(1-p)^k`$。对子集指示变量求平均并交换期望与有限求和，就得到同一个期望。即便不同子集互相重叠，这个平均的期望仍然成立。

若用束搜索、反复去重或让下一次回答参考上一次失败，候选之间不再符合这个独立采样设计。公式仍可描述当前池的组合比例，不能盲目宣称它是另一套独立生成机制的无偏估计。

<a name="code"></a>

## 代码怎样避开大阶乘

将组合数里的共同阶乘约去。若错误数已经少于 $`k`$，直接返回 1。否则连续乘每次抽到错误的条件概率。

```math
\frac{\binom{n-c}k}{\binom nk}
=\prod_{i=0}^{k-1}\frac{n-c-i}{n-i}
=\prod_{i=0}^{k-1}\left(1-\frac{c}{n-i}\right)
```

<!-- book:code:evaluation -->
<a name="code-evaluation"></a>

[查看源文件 `evaluation.py`](../../labs/solutions/evaluation.py)

```python
"""8.6 以问题为重采样单位。一行一个问题，不把同题的多条输出拆开。"""
import math
import torch


def pass_at_k(n, c, k):
    """每题 n 条中 c 条正确。返回不放回抽 k 条至少命中一次的概率。"""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("检查 n、c 和 k")
    if n - c < k:
        return 1.
    return -math.expm1(sum(math.log1p(-c/(n-i)) for i in range(k)))


def paired_interval(before, after, draws=2000, seed=0):
    """同一批问题的两个一维 CPU 评分。返回平均差和配对重采样的 2.5%、97.5% 分位数。"""
    if before.shape != after.shape or before.ndim != 1 or not before.numel():
        raise ValueError("两个分数列表应逐题对齐")
    diff = after.double() - before.double()
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randint(len(diff), (draws,len(diff)), generator=rng)
    means = diff[ids].mean(1)
    return torch.stack([diff.mean(),means.quantile(.025),means.quantile(.975)])
```

**预期输出 · 仅定义，不打印**

一道题有 4 个候选答案，其中 1 个正确。pass_at_k 算出不放回抽取 2 个时，至少命中一次的概率为 0.5。
<!-- /book -->

网页在小输入上直接相乘。练习包用 `log1p` 把接近 1 的乘积写成多个对数相加，用 `expm1` 恢复与 1 的差，降低小概率时的消减误差。$`k=1`$ 必须回到 $`c/n`$，$`c=0`$ 返回 0，$`k\gt{}n`$ 时没有足够候选，直接报错。

<a name="paired"></a>

## 同一道题前后变化，怎样报不确定性

设基线和新模型在同一批 $`N`$ 道题上各有一个分数。每题先做差 $`d_i=z_i^{\rm new}-z_i^{\rm old}`$。二元评分下，改对 $`g`$ 道、改错 $`l`$ 道，均值差为

```math
\bar d=\frac1N\sum_i d_i=\frac{g-l}{N}
```

第 9 章首个种子中，一个 GRPO 分支相对 SFT 改对 59 道、改错 13 道，净增 $`46/600=7.67`$ 个百分点。只报变化后的总数会丢掉退步的 13 道。后面可以按是否进位、答案长度等**事先定义**的条件排查它们。

配对自助法（paired bootstrap）把每道题的两个分数绑在一起。从题号里有放回地抽 $`N`$ 次，求这次的平均差，重复很多次，取 2.5% 和 97.5% 分位数作为近似区间。上面代码中 `ids` 形状为「重采样次数 × 题数」，每行构造一个模拟题集。大数据时可以分块，避免一次分配太多下标。

这个区间只描述把题目视作可重采样单位时的波动，默认题间近似独立。若同源题相关，应当整组抽取。用三个训练种子重复测同一套 600 题不能说成有 1800 道独立测试题。固定题集上的实测计数本身就是确定的，训练随机性要另外报告。

<a name="judge"></a>

## 模型裁判的偏差怎样排查

若任务有可执行的严格答案，先验证判分器，再考虑让语言模型担任裁判。开放式写作可以准备清晰量表和难例，隐藏作者身份，同一对回答交换位置评两次。记录交换后偏好是否随位置翻转、长回答胜率、平局率和与人工复核的一致性。两次都选第一个位置就不能当成投给了同一个模型。

将裁判版本、提示、温度、失败重试和解析失败处理写进评测记录。裁判无法解析的题目若全被删除，可能系统性地抬高分数。单列无效率，并在评测前规定主指标怎么处置。

<a name="practice"></a>

## 动手验收

网页实现 pass@k。再写 `labs/unit/evaluation.py`，运行 `python -m labs.check evaluation`。让新模型在所有题上都恰好多得 0.25，配对重采样区间应缩成一个点。若区间仍很宽，你可能给两组模型分别抽取了题号，破坏了配对。

给 [算术项目](design.md) 写一句精确的评测问题，包括数据隔离单位、每题生成次数、解码策略、严格评分规则和样本分母。若写不全，就先不要横比两个模型的百分数。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 5 条中 2 条正确，等概率不放回取 2 条，至少一次正确的概率？**

- A. 0.64
- B. 0.7
- C. 0.4

<details>
<summary>核对答案与理由</summary>

**B**　10 种等可能的两条组合中，只有从 3 条错里取 2 条的 3 种会全错。

</details>

**2. 相同 600 题用 3 个随机种子重复评估，共有多少道不同的题？**

- A. 600
- B. 1800
- C. 无法计算

<details>
<summary>核对答案与理由</summary>

**A**　同一批题被反复评估，题量没有增加。训练波动要单独看。

</details>

**3. 对一对回答交换位置后，裁判两次都选第一条，意味着什么？**

- A. 第一份模型稳胜
- B. 两次给了同一个答案
- C. 偏好随位置翻转，需记录为不一致

<details>
<summary>核对答案与理由</summary>

**C**　交换展示位置后，第一条已经是另一份回答。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-evaluation"></a>

#### 估计 pass@k

一题共生成 n 个候选，其中 c 个正确。不放回等概率抽 k 个，至少有一个正确的概率是多少？用逐步更新的乘积避免大阶乘。

- n · 候选总数，1 到 10000
- c · 正确个数，0 到 n
- k · 抽取数量，1 到 n

0 到 1 的实数，不是百分数。

```python
def solve(n, c, k):
    # 先算连续抽到 k 个错误答案的概率，再用 1 减去。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#evaluation/ide/evaluation)

**五选二**

输入　`[5,2,2]`

输出　`0.7`

连续两个错误的概率为 3/5 乘 2/4。

<details>
<summary>逐步提示</summary>

1. 先算连续抽到 k 个错误答案的概率，再用 1 减去。
2. 若错误数小于 k，则至少正确一次是必然事件。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**五选二**

```json
{"input":[5,2,2],"expected":0.7}
```

连续两个错误的概率为 3/5 乘 2/4。

**抽中必然**

```json
{"input":[5,4,2],"expected":1}
```

只有 1 个错误。

**完全失败**

```json
{"input":[8,0,3],"expected":0}
```

没有正确候选。

**恰有一个正确**

```json
{"input":[200,1,25],"expected":0.125}
```

唯一正确项被选中的概率是 25/200。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(n, c, k):
    if k>n-c:
        return 1.0
    miss = 1.0
    for i in range(k):
        miss *= (n-c-i)/(n-i)
    return 1-miss
```

</details>

**完整手写任务**　补全 [labs/unit/evaluation.py](../../labs/unit/evaluation.py)，从 仓库或练习包根目录运行 `python -m labs.check evaluation`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Evaluating Large Language Models Trained on Code，第 2.1 节](https://arxiv.org/abs/2107.03374) 用于 pass@k 的组合估计与独立采样条件。
- [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) 用于位置、冗长度和裁判偏差的检查设计。
- [SciPy 的 bootstrap 参考](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) 用于核对配对重采样与百分位法的区别。练习手写百分位区间，未调用库的默认区间算法。

<!-- book:footer -->
---

← 上一节 [8.5 Dr. GRPO 与 DAPO](stability.md)　·　[全书目录](../../README.md#contents)　·　下一节 [9.1 算术推理项目](design.md) →
<!-- /book -->

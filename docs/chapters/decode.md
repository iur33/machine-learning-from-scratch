# 5.3　温度、Top-k、Top-p 与束搜索

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-decode)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#decode)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#decode/ide)

建议先读　[5.2 词嵌入与困惑度](gpt.md)

<details>
<summary>本节目录</summary>

- [01　第一步先拿对位置](#position)
- [02　一组分数如何同时得到三种分布](#temperature)
- [03　留固定几个，还是留够一份概率](#filters)
- [04　两种过滤器一起用，顺序改变答案](#order)
- [05　贪心为什么会输给另一个开头](#beam)
- [06　从排序坐标回到词表坐标](#torch)
- [07　手写与故障排查](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

模型说下一个词最可能是“北京”，为什么有时你实际看到的却是“杭州”？先把产生概率的模型和根据概率挑选下一词的规则分开。我们会用一张只有四行的表，手算同一份分数在不同规则下如何变化。

<a name="position"></a>

## 第一步先拿对位置

模型给出 $`[B,T,V]`$ 的分数。$`B`$ 是序列条数，$`T`$ 是补齐后的长度，$`V`$ 是词表大小。一次生成只需要每条序列最后一个有效输入位置的 $`V`$ 个分数。

假设第一行是“我、想、去、填充”，第二行是“我、明天、想、去”。直接取 `logits[:, -1]` 会让第一条提示读取填充位置。没有填充或批内全部采用左填充、最后一列都是真词时，才可以这样简写。

令两行有效标记为 `[1,1,0,0]` 和 `[0,1,1,1]`，把 0 到 3 扩成两行，无效处换成负 1。按行取最大值得 1 和 3，配上样本号 0 和 1 取各自最后一行分数。

```python
# valid 为 [B,T] 的布尔表，每条提示至少有一个真词
assert valid.any(dim=1).all()
pos = torch.arange(valid.size(1), device=valid.device)
last = pos.expand_as(valid).masked_fill(~valid, -1).max(dim=1).values
rows = torch.arange(valid.size(0), device=valid.device)
scores = logits[rows, last]   # [B,V]
```

<!-- book:result -->
**预期输出**

需要有效位置表 valid 和模型分数 logits。按上面两条提示，最后一个真词“去”分别在第 2、3 列（从 0 开始），所以 last 为 [2, 3]。scores 有 2 行，每行保留整个词表的分数。没有打印，任一行全是填充都会触发断言。
<!-- /book -->

先把无效位置的编号设为 $`-1`$，再取每行最大编号。只写 `valid.sum(-1)-1` 得到的是从零开始的相对长度，左填充时不一定等于实际列号。注意力的有效位和位置编号也要采用同一份布局。

<a name="temperature"></a>

## 一组分数如何同时得到三种分布

把“明天去”固定为上下文，假设四个城市各用一个词元表示。用 A 表示北京、B 表示杭州、C 表示成都、D 表示西安。四个候选的原始分数依次取为 $`\ln6,\ln2,0,0`$。模型给出的分数还没变成概率，这些数可以平移到任何共同的基准上。

温度 $`\tau\gt{}0`$ 的规则是先把每个分数除以 $`\tau`$，再做 Softmax。固定两个候选，分母会相消，所以概率比尤其容易看。

```math
p_i(\tau)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}},\qquad
\frac{p_i(\tau)}{p_j(\tau)}
=\exp\!\left(\frac{z_i-z_j}{\tau}\right).
```

| 温度 | 归一化前的四个数 | A 的概率 | A 与 B 的概率比 |
|---|---|---|---|
| $`1/2`$ | $`36,4,1,1`$ | $`36/42\approx0.857`$ | 9 |
| $`1`$ | $`6,2,1,1`$ | 0.600 | 3 |
| $`2`$ | $`\sqrt6,\sqrt2,1,1`$ | 约 0.418 | $`\sqrt3`$ |

改变正温度不会调换候选的排名。它改变的是抽样时各项所占的比例。如果之后始终只选最大分数，改变温度通常不会改变选择。

当温度趋近零，概率集中在并列最高的候选上。代码不能直接除以零，确定性的贪心解码可以直接取 `argmax`。温度很高时，有限分数对应的概率趋于均匀。低温能让输出更集中，模型最有把握的答案也可能是错的。

温度为一半时，$`e^{(\ln6)/(1/2)}=36`$。另三项 2、1、1 变成 4、1、1。总和 42，最大项变为 $`36/42`$。

<a name="filters"></a>

## 留固定几个，还是留够一份概率

先取温度 1 的 $`[0.6,0.2,0.1,0.1]`$。Top-k 按排名保留前 $`k`$ 项。取 $`k=2`$，剩余质量为 0.8，重新除以这个和，得到 $`[0.75,0.25,0,0]`$。

Top-p 也叫核采样。将概率降序排列为 $`p_{(1)},\ldots,p_{(V)}`$，取一个阈值 $`\rho\in(0,1]`$。找第一个让累计概率达到阈值的位置 $`k^\star`$。

```math
k^\star=\min\left\{k:\sum_{j=1}^{k}p_{(j)}\ge\rho\right\}.
```

令 $`\rho=0.85`$，从左到右累计为 0.6、0.8、0.9、1。前两项仍然不够，第三项必须保留。重新归一后得到 $`[2/3,2/9,1/9,0]`$。C 和 D 并列，本节选择编号更小的 C。其他实现可能把临界处的同分候选一起保留，复现时要写清并列规则。

错误实现经常用 `cumsum <= p` 直接作保留条件。遇到 0.85，跨过阈值的第三项被删掉。如果第一项就有 0.95，它甚至会把所有项都删掉。改成看**加入当前词以前**的累计质量是否小于阈值，就能留下跨过阈值的那一项。

累计概率为 `[0.6,0.8,0.9,1.0]`，减去各自概率得此前累计 `[0,0.6,0.8,0.9]`。阈值 0.85 时保留前三项，第三项正是首次跨过阈值的词。

先把温度设为 1，Top-k 设为 4，四项都能到达最后一轮筛选。沿着 B 这一行从左往右读。杭州原先占 20%，移除 D 后，剩下的总概率为 90%，所以杭州变成 $`0.2/0.9\approx22.2\%`$。

<!-- book:widget:decode -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/decode-1.png">
  <img src="../images/figures/decode-1.png" width="100%" alt="图 5.3-1　Top-k 与 Top-p 筛选后的候选范围">
</picture>

**图 5.3-1　Top-k 与 Top-p 筛选后的候选范围。** A、B、C、D 分别是北京、杭州、成都、西安。前两项合计 0.8，低于 0.85。按字母顺序打破并列，加入 C 后达到 0.9。把前三项各除以 0.9，杭州就从 20% 变成约 22.2%。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#decode/filters)
<!-- /book -->

这就能回答开头的问题。选概率最大的词会得到北京，按最右一列随机抽一个词，杭州也有机会被选中。将 Top-k 从 4 降为 3，注意这次 C 能否留到最后。

<a name="order"></a>

## 两种过滤器一起用，顺序改变答案

仍用上面的四项概率。令 $`k=3,\rho=0.85`$。先 Top-k 得到前三项，它们的总质量为 0.9。归一后前两项合起来是 $`0.8/0.9\approx0.889`$，已经超过阈值，所以 Top-p 只留下 A、B。

反过来先 Top-p，原始分布要到 C 才够 0.85。之后 Top-k 保留三个，结果仍有 A、B、C。比较实验时至少要保存温度、两个截断值、应用顺序、随机种子、结束符和最大生成长度。

最后留在词表上的分布记为 $`q`$。一次随机抽样是从 $`q`$ 中抽一个编号。语言模型原本给出的概率 $`p`$ 和实际动作分布 $`q`$ 可能不同。到策略梯度章节，若要用采样策略的对数概率做更新，这个差异不能丢掉。

选下一个词就是后文强化学习中的一次动作。记录采样概率时，要注明它来自哪一步过滤后的分布，否则重算的概率比可能失真。

<a name="beam"></a>

## 贪心为什么会输给另一个开头

考虑一个只生成两个词的玩具任务。第一步 A、B 的概率是 0.6、0.4。选 A 后，第二步的最大条件概率只有 0.51。选 B 后，第二步的最大条件概率为 0.95。

| 路径 | 首词概率 | 下一词条件概率 | 联合概率 |
|---|---|---|---|
| A → X | 0.6 | 0.51 | 0.306 |
| A → Y | 0.6 | 0.49 | 0.294 |
| B → X | 0.4 | 0.95 | 0.380 |
| B → Y | 0.4 | 0.05 | 0.020 |

贪心第一步就丢掉 B，最后选择 A → X。宽度为 2 的束搜索（beam search）保留两条首词路径，第二步把四个候选放在一起比较，得到 B → X 和 A → X。

为了避免很多小数相乘下溢，实际按对数概率相加。记第 $`h`$ 条保留前缀的累计分数为 $`s_h`$，词元 $`j`$ 的新路径分数为

```math
s_{h,j}=s_h+\ln p_\theta(j\mid\text{prefix}_h).
```

把 $`[K,V]`$ 展平，候选编号 $`r=hV+j`$。从展平表取到 $`r`$ 后，用整除 $`V`$ 找父路径，用除以 $`V`$ 的余数找新词。父路径变换时，已经保存的键值缓存也必须按同一组父编号重新排列。

这里 K 是保留的前缀条数，V 是词表大小。若每个前缀能接三个词，两条前缀共六个扩展。先加各自的历史对数概率，再从六个数里统一选。

有限束宽仍可能过早丢掉最佳前缀。实际解码还要管理已结束序列和不同长度的比较。每多乘一个不超过 1 的条件概率，累计对数分数不会增加，短回答往往有优势。若引入长度惩罚，优化的排序准则就改变了，必须和原始对数概率分开记录。

概率不超过 1，对数就不大于零。多生成一个词，累计分数只会下降或持平，直接比较不同长度时容易偏短。

<a name="torch"></a>

## 从排序坐标回到词表坐标

<!-- book:code:decode -->
<a name="code-decode"></a>

[查看源文件 `decode.py`](../../labs/solutions/decode.py)

```python
"""5.3 教学约定：先温度，再 top-k，重新归一后再 top-p。"""
import torch


def filtered(logits, temperature=1., k=None, p=1.):
    """输入 [B,V] 有限分数。相同分数保留较小编号，返回原词表顺序的概率。"""
    if not (temperature>0 and 0<p<=1):
        raise ValueError("要求正温度及 0<p<=1")
    v = logits.size(-1)
    if k is None:
        k = v
    if type(k) is not int or not 1 <= k <= v:
        raise ValueError("k 超出词表")
    score, ids = torch.sort(logits,dim=-1,descending=True,stable=True)
    top = (score[...,:k] / temperature).softmax(-1)
    before = torch.cat([torch.zeros_like(top[...,:1]),top.cumsum(-1)[...,:-1]],-1)
    if p < 1:
        top = top.masked_fill(before >= p,0.)
    top = top / top.sum(-1,keepdim=True)
    return torch.zeros_like(logits).scatter(-1,ids[...,:k],top)


def beam_step(prefix_logp, next_logp, width):
    """固定长度且没有结束符的单步束扩展。返回父束编号、词编号、累计分数。"""
    score = prefix_logp[:, None] + next_logp
    values, indices = score.flatten().topk(width)
    return indices // score.size(1), indices % score.size(1), values
```

**预期输出 · 仅定义，不打印**

输入一行浮点分数 [[0.,2.,2.]]，只保留最高分的词（k=1）。并列时 filtered 选择编号较小的词，按原词表顺序返回 [[0.,1.,0.]]。
<!-- /book -->

`score` 和 `ids` 同时保留排序后的值和原编号。`before` 在最前面插入一列零，表示第一项之前没有质量。掩码完成后再归一化。最后的 `scatter` 会把值送回原词表编号，避免把“第 0 名”误当作“编号 0 的词”。

原序 `[0.3,0.6,0.1]` 排序得 `[0.6,0.3,0.1]`，编号 `[1,0,2]`。保留两个并归一后是 `[2/3,1/3,0]`，按编号放回得 `[1/3,2/3,0]`。

以原序概率 $`[0.3,0.6,0.1]`$ 为例，排序后编号是 $`[1,0,2]`$。阈值 0.8 保留编号 1 和 0。返回给采样器的概率应该是 $`[1/3,2/3,0]`$。忘记送回原位，概率和仍是 1，最常抽到的词却换了。

`beam_step` 演示单次等长扩展，输入的 `next_logp` 必须是按每个前缀分别归一后的对数概率。直接拿不同前缀的原始 logits 横向比较，会受到各行任意平移量的影响。

`prefix_logp[:,None]` 把 `[K]` 变成 `[K,1]`，加到 `[K,V]` 的每一行。展平后下标 i 的父束是 `i // V`，新词是 `i % V`。

<a name="practice"></a>

## 手写与故障排查

| 现象 | 先查哪个数 |
|---|---|
| 偶尔没有候选 | 比较第一项和阈值，确认跨线项保留 |
| 多次改变温度，输出完全相同 | 确认是在抽样还是一直取最大值 |
| 每行概率无误，但抽出的编号不对 | 对照排序后的编号表和原词表 |
| 第二步所有候选都来自同一个父路径 | 检查是否把父路径的累计分数加了两次 |

先让一行分数全相等，设 k 为 2，候选有三个。按本题平局约定，结果应为 `[0.5,0.5,0]`。再减小 p，检查过滤后的和仍为 1。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 概率为 [0.6,0.2,0.1,0.1]，Top-p 的阈值为 0.85。按本节规则留多少项？**

- A. 2
- B. 3
- C. 4

<details>
<summary>核对答案与理由</summary>

**B**　累计质量从 0.8 变到 0.9，跨过阈值的第三项要保留。

</details>

**2. 把一行原始分数除以一个正温度，哪个性质保持不变？**

- A. 候选排名
- B. 概率的具体值
- C. 熵的数值

<details>
<summary>核对答案与理由</summary>

**A**　所有分数乘以同一正数，大小关系不变。概率的集中程度通常会变。

</details>

**3. 束搜索选中了原先第 1 束的两个孩子。两份历史缓存从哪取？**

- A. 各自原位置
- B. 按新词编号取
- C. 都从原第 1 束取

<details>
<summary>核对答案与理由</summary>

**C**　缓存属于生成这个新词以前的前缀，所以随父束索引移动。

</details>
<!-- /book -->

网页题先处理降序概率，手算阈值刚好相等和刚好越界两种情况。再用 `labs/unit/decode.py` 完成批量过滤与单步束搜索，运行 `python -m labs.check decode`。最后自己设计一组两个父路径都应入选的例子。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-decode"></a>

#### 找出跨过阈值的那个词

p 已按概率从大到小排列且总和为 1，阈值 t 在 0 和 1 之间。保留累计概率第一次达到或超过阈值的最短前缀，再归一化。只返回保留项。

- p　按概率降序排列，非负且和为 1。
- t　阈值，满足 0 < t ≤ 1。

保留的概率重新归一后按原顺序返回。

```python
def solve(p, t):
    # 先把当前项加入，再检查累计概率。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#decode/ide/decode)

**跨过阈值**

输入　`[[0.6,0.25,0.15],0.8]`

输出　`[0.705882353,0.294117647]`

先把当前项加入，再检查累计概率。

<details>
<summary>逐步提示</summary>

1. 先把当前项加入，再检查累计概率。
2. 将保留的每项除以保留总质量。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**跨过阈值**

```json
{"input":[[0.6,0.25,0.15],0.8],"expected":[0.705882353,0.294117647]}
```

先把当前项加入，再检查累计概率。

**首项已足够**

```json
{"input":[[0.6,0.4],0.5],"expected":[1]}
```

将保留的每项除以保留总质量。

**恰好相等**

```json
{"input":[[0.5,0.25,0.25],0.75],"expected":[0.666666667,0.333333333]}
```

将保留的每项除以保留总质量。

**保留全部正值**

```json
{"input":[[0.5,0.25,0.25],1],"expected":[0.5,0.25,0.25]}
```

阈值为 1 时要读完全部正概率。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(p, t):
    total, out = 0, []
    for v in p:
        out.append(v)
        total += v
        if total >= t:
            break
    return [v/total for v in out]
```

</details>

**完整手写任务**　补全 [labs/unit/decode.py](../../labs/unit/decode.py)，从 仓库或练习包根目录运行 `python -m labs.check decode`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Holtzman 等，The Curious Case of Neural Text Degeneration](https://arxiv.org/pdf/1904.09751) 提出核采样，关注按分布动态确定候选集合。
- [Transformers 生成策略](https://huggingface.co/docs/transformers/en/generation_strategies) 用于区分贪心、抽样和束搜索。本节给出确定的过滤次序方便复算。
- [动手学深度学习，束搜索](https://zh.d2l.ai/chapter_recurrent-modern/beam-search.html) 说明保留有限个候选前缀与完整搜索的关系。

<!-- book:footer -->
---

← 上一节 [5.2 词嵌入与困惑度](gpt.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.4 KV Cache 与 GQA](cache.md) →
<!-- /book -->

# 5.2　词嵌入、自回归建模与困惑度

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-gpt)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#gpt)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#gpt/ide)

建议先读　[5.1 BPE 与对话模板](tokenizer.md)　·　[1.3 Softmax 与交叉熵](softmax.md)

<details>
<summary>本节目录</summary>

- [01　查表等价于挑选矩阵的行](#lookup)
- [02　相同词元的梯度为什么相加](#backward)
- [03　给下一个词建立条件分布](#chain)
- [04　为什么输出投影又回到词表大小](#logits)
- [05　一次移位把语言模型变成多分类](#shift)
- [06　困惑度的数字在说什么](#ppl)
- [07　把三个问题分别写成函数](#torch)
- [08　从词表到输出的手写检查](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

“猫 看 猫”里有三个位置，却只有两个不同的词。查表时，两个“猫”取同一行。反向传播时，它们给出的改动意见怎样合到一起？再沿着这三行向量走到词表输出，就能解释语言模型每一行究竟在预测谁。

<a name="lookup"></a>

## 查表等价于挑选矩阵的行

设词表大小 $`V=4`$，嵌入宽度 $`D=2`$。把“猫”编号定为 2，“看”定为 1。编号只是索引，不能当成连续的数值特征送进线性回归。

```math
E=\begin{bmatrix}0&0\\1&-1\\2&3\\4&0\end{bmatrix},\qquad
I=[2,1,2].
```

嵌入表的行号从 0 开始。查到编号 2，要取从上往下数的第三行 $`[2,3]`$。按“猫、看、猫”的顺序，依次读编号 2、1、2。换成独热（one-hot）表示，把每个编号变成宽度为 $`V`$、只有对应坐标是 1 的行向量。三个行向量上下排列得到选择矩阵 $`S`$。

```math
S=\begin{bmatrix}0&0&1&0\\0&1&0&0\\0&0&1&0\end{bmatrix},\qquad
X=SE=\begin{bmatrix}2&3\\1&-1\\2&3\end{bmatrix}.
```

乘法 $`[3,4]@[4,2]`$ 中间的 4 是词表轴，求和时只有一个系数为 1，所以结果选中一整行。实际实现直接收集这些行，避免真的创建庞大的独热表。若有 $`B`$ 条序列，输入整数张量为 $`[B,T]`$，输出增加一条特征轴，变成 $`[B,T,D]`$。

每个位置若展开成 V 维独热行，`[B,T,V] @ [V,D]` 得 `[B,T,D]`。只有一行权重乘 1，直接按编号取这一行即可。

同一个编号的初始嵌入相同。经过因果注意力以后，第二个“猫”前面已有“猫 看”，可以得到与第一个“猫”不同的上下文表示。这两个层次要分开想。

<a name="backward"></a>

## 相同词元的梯度为什么相加

令标量损失为 $`\mathcal L`$，后面网络传回 $`G=\partial\mathcal L/\partial X`$。第 $`t`$ 个位置第 $`j`$ 个特征等于 $`E_{I_t,j}`$。改变词表第 $`v`$ 行的第 $`a`$ 个坐标，只影响编号恰好为 $`v`$ 且特征恰好是 $`a`$ 的位置。

第 v 行第 d 列收到 $`\sum_{b,t}(\partial L/\partial H_{btd})\mathbf1[I_{bt}=v]`$。同一编号在两处出现，就把那两处的第 d 项相加。

```math
\frac{\partial X_{tj}}{\partial E_{va}}
=\mathbf 1[I_t=v]\mathbf 1[j=a].
```

把所有路径乘起来再求和。对 $`j`$ 的求和只留下第 $`a`$ 项，对 $`t`$ 的求和留下所有访问第 $`v`$ 行的位置。

```math
\frac{\partial\mathcal L}{\partial E_{va}}
=\sum_{t:I_t=v}G_{ta},
\qquad \nabla_E\mathcal L=S^\top G.
```

取这三个位置的上游梯度分别为 $`[1,2]`$、$`[3,0]`$、$`[-1,4]`$。第二个“猫”给第一坐标的意见抵消了第一个“猫”的意见，第二坐标则加在一起。

```math
G=\begin{bmatrix}1&2\\3&0\\-1&4\end{bmatrix},\qquad
S^\top G=\begin{bmatrix}0&0\\3&0\\0&6\\0&0\end{bmatrix}.
```

这里的 $`S^\top`$ 把属于同一词表行的贡献收回去。批量时还要把不同样本的贡献一起相加。上游如果已经包含平均损失的分母，就不要再随手除一次出现次数。

先从左往右查表。左侧编号 2 的一行，连到右侧两个“猫”。切到“累加梯度”后，改从右往左读。只取两条连线上的梯度相加，$`[1,2]+[-1,4]=[0,6]`$。这里的 6 是损失对参数的导数，表中原来的 3 要等优化器更新后才会改变。

<!-- book:widget:embedding -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/gpt-1.png">
  <img src="../images/figures/gpt-1.png" width="100%" alt="图 5.2-1　重复词元读取同一行嵌入表">
</picture>

**图 5.2-1　重复词元读取同一行嵌入表。** “猫”的编号为 2，在嵌入表中对应从上往下的第三行 [2, 3]。两个“猫”都读这一行，反向时两处梯度 [1, 2] 和 [−1, 4] 加回同一行，得到 [0, 6]。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#gpt/backward)
<!-- /book -->

结论限定在普通查表支路。若使用 `padding_idx`、按词频缩放梯度或输入输出权重共享，实际参数梯度会受相应约定影响。尤其是权重共享时，一个没有作为输入出现的词，仍可能从输出分类器收到梯度。

共享权重时，输入端只读到出现过的编号，输出端却用整个词表作 Softmax 分母。一个没被查过的词仍可能从输出端收到梯度。

<a name="chain"></a>

## 给下一个词建立条件分布

把序列写成 $`x_0,x_1,\ldots,x_T`$，其中 $`x_0`$ 是固定的开始符。自回归表示生成第 $`t`$ 个词时，以前面已经出现的词作为条件。按概率乘法公式，

```math
p_\theta(x_{1:T}\mid x_0)
=\prod_{t=1}^T p_\theta(x_t\mid x_{0:t-1}).
```

这条分解来自条件概率定义，不需要假设各位置独立。模型选用有限的上下文长度、共享参数和某种网络结构，才是在约束怎样估计这些条件概率。

当目标序列已经观测到，固定数据、改变参数，右边同一个乘积就作为参数的似然。词元是离散变量，这里使用概率质量。若观测连续信号，最大似然通常使用概率密度，单点的密度与取到那个精确数的概率不能混用。

对一条示范“开始、猫、看、猫、结束”，假设真实词在四行中的条件概率为 $`1/2,1/4,1/2,1/4`$。整条示范给定开始符的概率为 $`1/64`$。取负自然对数后得到 $`\ln64`$。这正好是四个分类交叉熵的和。

$`p(x_1,x_2,x_3\mid x_0)=p(x_1\mid x_0)p(x_2\mid x_0,x_1)p(x_3\mid x_0,x_1,x_2)`$。每项只比前一项多看一个真实词。

<a name="logits"></a>

## 为什么输出投影又回到词表大小

堆叠若干块以后，最后隐藏状态 $`H`$ 仍有每个词的 $`D`$ 个特征。现在要给词表里的每个候选一个分数。用数学右乘矩阵 $`W_{\rm out}\in\mathbb R^{D\times V}`$，省略偏置。

可把 B 乘 T 个位置看成同样长的行，每行右乘 `[D,V]`。若复用词表 `[V,D]`，要先转置。输出最后一轴是候选词编号。

```math
Z=HW_{\rm out},\qquad
p_{b,t,v}=\frac{\exp Z_{b,t,v}}{\sum_{k=0}^{V-1}\exp Z_{b,t,k}}.
```

| 量 | 形状 | 当前任务里的意义 |
|---|---|---|
| 输入编号 | $`B\times T`$ | 哪些词已经给模型 |
| 最后一层输出 | $`B\times T\times D`$ | 每个位置读完前缀后的表示 |
| logits | $`B\times T\times V`$ | 每个位置对所有候选词的原始分数 |
| 第 $`t`$ 行的标签 | 标量 | 原序列第 $`t+1`$ 个词的编号 |

PyTorch 的 `nn.Linear(D,V)` 权重存作 $`[V,D]`$，和输入嵌入矩阵外形一致。若把两者绑定成同一个参数对象，计算时相当于 $`HE^\top`$。这叫权重共享。两个形状相同的独立矩阵没有自动共享，第 5.5 节的教学模型保留两张独立的表，便于追踪每条梯度。

<a name="shift"></a>

## 一次移位把语言模型变成多分类

把五个词都送入模型，同时让第 0 到第 3 行分别预测第 1 到第 4 个词。最后一个位置没有下一词标签，因此丢掉最后一行分数。最前面的开始符没有更早的预测位置，因此丢掉第一个标签。

```python
scores = logits[:, :-1, :]      # [B,T-1,V]
labels = ids[:, 1:]             # [B,T-1]
loss = F.cross_entropy(scores.reshape(-1, scores.size(-1)),
                       labels.reshape(-1))
```

<!-- book:result -->
**预期输出**

需要模型给出的 logits 和词元编号 ids，代码不打印。“开始、猫、看、猫、结束”这 5 个词产生 4 个预测目标。若真实词的概率依次为 1/2、1/4、1/2、1/4，loss 是四项的平均损失 ln(64)/4，约为 1.0397。
<!-- /book -->

这里假设没有填充，显式调用的交叉熵接收原始分数。若模型内部的 `forward(labels=...)` 已经执行移位，外面再做一次就会让每一行去猜下下个词。看输出长度不一定能发现这种错误，直接打印三个位置的输入词和目标词才可靠。

把输入写成“开始、猫、看、猫”，正下方依次写“猫、看、猫、结束”。第一列用开始符预测猫。若接口内部已经错开，外面就不要再移一次。

| 预测行 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 已读到 | 开始 | 猫 | 看 | 猫 |
| 下一词 | 猫 | 看 | 猫 | 结束 |

训练时，可以一次并行计算所有前缀。每一行都在正确的历史词上预测下一项，这叫教师强制。生成时，历史里包含自己刚才生成的词。只要前一步生成错了，下一步面对的上下文就变了。所以验证集交叉熵很低，也不保证一连串自由生成都正确。

<a name="ppl"></a>

## 困惑度的数字在说什么

取所有实际计入损失的目标集合 $`\mathcal I`$，记目标总数 $`N\gt{}0`$。第 $`i`$ 个正确词的条件概率为 $`p_i`$。先按词取平均负对数似然，再取指数，定义困惑度（Perplexity，PPL）。

```math
\bar{\mathcal L}=-\frac{1}{N}\sum_{i\in\mathcal I}\ln p_i,
\qquad {\mathrm{PPL}}=e^{\bar{\mathcal L}}.
```

把求和还原成连乘，得到 $`{\mathrm{PPL}}=(\prod_i p_i)^{-1/N}`$。它是正确词概率几何平均的倒数。上面的四个词总概率为 $`1/64`$，因此困惑度为 $`64^{1/4}=\sqrt8\approx2.828`$。若每一步都在四个候选上均匀分配概率，困惑度恰为 4。

$`e^{-\sum_i\ln p_i/N}=(\prod_i p_i)^{-1/N}`$，即真词概率几何平均的倒数。每次都给真词 1/4 时，困惑度正好是 4。

现在设第一批只有 1 个有效目标，总损失为 0。第二批有 3 个目标，总损失为 $`3\ln2`$。按词正确合并得到 $`2^{3/4}\approx1.682`$。直接平均两批的困惑度会得到 1.5，先等权平均两批的损失再取指数则得到 $`\sqrt2`$。三种算法给出了三个答案。

真实评测还要匹配分词器、目标掩码、文档边界和可用上下文。滑动窗口重叠时，可以重复提供历史上下文，但不要重复给同一目标计分。

<a name="torch"></a>

## 把三个问题分别写成函数

<!-- book:code:gpt -->
<a name="code-gpt"></a>

[查看源文件 `gpt.py`](../../labs/solutions/gpt.py)

```python
"""5.2 查表、反向汇总与语料级困惑度。"""
import torch
from torch.nn import functional as F


def lookup_backward(ids, grad, vocab):
    """ids 为 [B,T]，上游梯度 [B,T,D]。返回 [V,D]，重复编号累加。"""
    out = grad.new_zeros(vocab, grad.size(-1))
    return out.index_add(0, ids.flatten(), grad.flatten(0, 1))


def next_nll(logits, ids, valid):
    """无内部断点，位置对齐一次。返回有效目标的负对数似然之和与计数。"""
    keep = valid[:, 1:] & valid[:, :-1]
    y = ids[:, 1:].masked_fill(~keep, -100)
    z = logits[:, :-1].reshape(-1,logits.size(-1))
    total = F.cross_entropy(z,y.flatten(),reduction="sum",ignore_index=-100)
    return total, keep.sum()


def perplexity(batches):
    """输入多个 (总损失, 目标数)。汇总后再取指数。"""
    sums, counts = zip(*batches)
    n = sum(counts)
    if n == 0:
        raise ValueError("没有有效目标")
    return torch.exp(sum(sums)/n)
```

**预期输出 · 仅定义，不打印**

若编号 2 出现两次，对应梯度是 [1,2] 和 [3,4]，lookup_backward 会把它们加到同一行。编号 2 的梯度为 [4,6]，未出现的编号对应全零行。
<!-- /book -->

`ids.flatten()` 与 `grad.flatten(0,1)` 把批次和时间合成一个访问列表，前后排列必须一致。`index_add` 按编号把向量加到相应的行。如果写成普通索引赋值，同一行多次访问可能只留下最后一个结果。

编号展平为 `[B*T]`，梯度同步摊为 `[B*T,D]`。`index_add_` 沿第零轴把每行加到对应词条。重复编号要累加，不能覆盖。

`next_nll` 先检查相邻两个位置都有效，适用于连续的真实词加两端填充。如果两份文档首尾紧接着放，还需要段编号来挡住跨文档目标。`perplexity` 接受按批累积的总和与计数，留到最后才除。

左填充序列“填充、开始、猫”里，第一对的目标虽有效，输入仍是填充。两端有效性取交集后，只剩开始预测猫这一对。

<a name="practice"></a>

## 从词表到输出的手写检查

用两条不等长句子，其中至少一个编号出现两次。先画出选择矩阵，再对照 `nn.Embedding` 得到梯度。随后把四类分数都置成零。每一行都是均匀分布，所以无论有几个有效目标，困惑度都应是 4。

`lookup_backward` 返回 `[V,D]`，`next_nll` 从 `[B,T,V]` 与两张 `[B,T]` 表得到总损失和计数，`perplexity` 汇总为标量。先用单条三词无填充样本检查计数为 2。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 编号 2 的两个位置分别传回 [1,2] 和 [−1,4]，普通查表支路得到什么？**

- A. [0,6]
- B. [0,3]
- C. [−1,4]

<details>
<summary>核对答案与理由</summary>

**A**　同一参数通过两个位置影响损失，两条反向路径要相加。

</details>

**2. 给定开始符、猫、结束符三个输入，最多能构造几个相邻预测目标？**

- A. 1
- B. 2
- C. 3

<details>
<summary>核对答案与理由</summary>

**B**　开始符预测猫，猫预测结束符。最后一行没有给定的下一个词。

</details>

**3. 四类词元始终均匀预测，非空数据上的困惑度是多少？**

- A. 0.25
- B. ln 4
- C. 4

<details>
<summary>核对答案与理由</summary>

**C**　每个正确词的负对数概率为 ln 4，再取自然指数回到 4。

</details>
<!-- /book -->

网页题要求从重复编号手写梯度汇总。离线包里完成 `labs/unit/gpt.py` 并运行 `python -m labs.check gpt`。下一节会固定一行 logits，让你比较不同的选词策略。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-gpt"></a>

#### 沿重复编号累积嵌入梯度

一条序列可能多次出现同一个词。把每次查表输出收到的梯度加回嵌入表中的对应行。

- ids　从 0 开始的词元编号。
- g　每个出现位置一行梯度。
- vocab　词表大小，至多 48。

词表大小行、特征宽度列的梯度表。未出现的行全为零。

```python
def solve(ids, g, vocab):
    # 分别创建每一行，不要让多行共享同一个列表。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#gpt/ide/gpt)

**重复词**

输入　`[[2,0,2],[[1,2],[3,0],[-1,4]],4]`

输出　`[[3,0],[0,0],[0,6],[0,0]]`

词 2 的两个梯度相加。

<details>
<summary>逐步提示</summary>

1. 分别创建每一行，不要让多行共享同一个列表。
2. 遍历位置，将对应的整行累加到其词元编号上。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**重复词**

```json
{"input":[[2,0,2],[[1,2],[3,0],[-1,4]],4],"expected":[[3,0],[0,0],[0,6],[0,0]]}
```

词 2 的两个梯度相加。

**同词抵消**

```json
{"input":[[0,0],[[3],[-3]],1],"expected":[[0]]}
```

梯度带符号。

**只有词尾出现**

```json
{"input":[[2],[[5,3]],3],"expected":[[0,0],[0,0],[5,3]]}
```

检查未访问的行是否也被改写。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(ids, g, vocab):
    out = [[0]*len(g[0]) for _ in range(vocab)]
    for idx, row in zip(ids, g):
        for j, x in enumerate(row):
            out[idx][j] += x
    return out
```

</details>

**完整手写任务**　补全 [labs/unit/gpt.py](../../labs/unit/gpt.py)，从 仓库或练习包根目录运行 `python -m labs.check gpt`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) 用来核对编号、权重形状、填充行和按频率缩放的例外。
- [动手学深度学习，语言模型与数据集](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html) 提供条件分解和序列窗口的讲解顺序。
- [Hugging Face 的困惑度评测说明](https://huggingface.co/docs/transformers/en/perplexity) 说明固定上下文和滑窗计分的影响。这里补了不等长批次不能直接平均的反例。

<!-- book:footer -->
---

← 上一节 [5.1 BPE 与对话模板](tokenizer.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.3 采样与束搜索](decode.md) →
<!-- /book -->

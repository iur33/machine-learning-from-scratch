# 5.5　拼装并预训练 MiniGPT

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-minigpt)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#minigpt)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#minigpt/ide)

建议先读　[4.5 Transformer Block](block.md)　·　[5.2 词嵌入与困惑度](gpt.md)　·　[5.4 KV Cache 与 GQA](cache.md)

<details>
<summary>本节目录</summary>

- [01　从字符串切出训练样本](#window)
- [02　一个最小语言模型里有哪几层](#stack)
- [03　动手数出一千多万个参数](#count)
- [04　代码里的两条前向路线](#torch)
- [05　从十个分类目标得到一条损失](#objective)
- [06　把训练程序拆成一次更新](#training)
- [07　怎样知道每一层真的接对了](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

一串字符经过词嵌入、多个解码器块和词表投影之后，为什么能自己接着写？这节把第 4 章手写的组件接成一台小语言模型。我们以两位数加法为例，从输入窗口、参数量一直算到训练记录里的一行损失。

<a name="window"></a>

## 从字符串切出训练样本

先只用一条算式 `28+37=065`。为了让输出长度固定，结果补齐三位。加上开始标记 `^` 和结束标记 `$`，一共 11 个字符。这个教学任务将每个字符看成一个词元，用显式词表替代通用分词器。

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 输入 | ^ | 2 | 8 | + | 3 | 7 | = | 0 | 6 | 5 |
| 目标 | 2 | 8 | + | 3 | 7 | = | 0 | 6 | 5 | `$` |

注意第 6 列读完等号，接下来要预测百位。第 9 列读完最后一个数字，接下来要预测结束符。若统一把全部 11 个编号送进模型，也可以在算损失时用 `logits[:, :-1]` 与 `ids[:, 1:]` 对齐。这两种构造只能选择一次。

三维 `logits[:, :-1]` 等价于 `logits[:, :-1, :]`，只丢最后一个位置，所有词表列都保留。对齐的目标从第二个编号开始。

如果语料是一长串编号，给定输入长度 $`t`$ 和步长 $`s`$，第 $`k`$ 个窗口从 $`a=ks`$ 开始。它需要 $`x_a,\ldots,x_{a+t}`$ 共 $`t+1`$ 个符号。长度 $`N`$ 的语料能形成的完整窗口数是

```math
n=\max\left(0,\left\lfloor\frac{N-1-t}{s}\right\rfloor+1\right).
```

沿用 `^28+37=065$` 这 11 个字符，取窗口长度 4、步长 3。一个窗口要用连续 5 个字符，最后一个合法起点为 $`11-5=6`$，所以起点有 0、3、6 三个。先看起点 0，取出 `^28+3`。输入用前四个字符 `^28+`，目标用后四个字符 `28+3`。

图里的列号都指向原文。要配成一道预测题，把输入行的一格和目标行右边一格对起来。例如看到位置 3 的加号，就要预测位置 4 的 3。

<!-- book:widget:windows -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/minigpt-1.png">
  <img src="../images/figures/minigpt-1.png" width="100%" alt="图 5.5-1　把同一段字符错开一位形成监督信号">
</picture>

**图 5.5-1　把同一段字符错开一位形成监督信号。** 蓝色窗口的最后一个输入是加号，它的目标是原文右边的 3。把下排向左平移一格，就能看出训练中每个位置的预测任务。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#minigpt/window)
<!-- /book -->

换到起点 3，输入应为 `+37=`，目标为 `37=0`。此时最后一道预测题是等号后面的百位 0。

再缩短语料。$`N=5,t=2,s=2`$ 时得到 2 个窗口，起点为 0 和 2。相邻窗口共享边界上的词。如果先切成重叠窗口再随机分训练集、验证集，同一段原文可能同时出现。先按原文或问题分组，再在各部分内部切窗。

第 k 个窗口起点 ks，最后一个目标在 $`ks+t`$，故 $`k\le(N-1-t)/s`$。从零开始计数，窗口数为 $`\max(0,\lfloor(N-1-t)/s\rfloor+1)`$。

<a name="stack"></a>

## 一个最小语言模型里有哪几层

第 $`b`$ 条序列的第 $`t`$ 个编号记作 $`I_{b,t}`$。输入层的嵌入表 $`E\in\mathbb R^{V\times D}`$ 每行对应一个编号。第 0 层的特征是 $`X^{(0)}_{b,t,:}=E_{I_{b,t},:}`$。接下来依次通过 $`L`$ 个有独立权重的解码器块。

编号 `I[0,1]=4` 取嵌入表下标 4 的整行。一个整数换成 D 个数，`[B,T]` 因此多出最后一轴，变成 `[B,T,D]`。

```math
X^{(\ell+1)}=\mathrm{Block}_\ell(X^{(\ell)}),
\qquad \ell=0,\ldots,L-1.
```

每个块内部已经做过位置旋转，所以这里不再无意中额外叠加一套位置嵌入。最后对每行做 RMSNorm，再投影到词表。记投影的数学右乘矩阵为 $`W_{\rm out}`$。

$`W_{\rm out}`$ 有 D 行 V 列。共享嵌入时使用 $`E^\top`$，每个位置从 D 个隐藏特征变为 V 个词表分数，参数只计一份。

```math
Z=\mathrm{RMSNorm}(X^{(L)})W_{\rm out}.
```

| 节点 | 训练实例的形状 | 检查含义 |
|---|---|---|
| 输入编号 | $`128\times11`$ | 一批有 128 道题 |
| 词嵌入与层输出 | $`128\times11\times384`$ | 每个位置 384 个特征 |
| 单层的查询 | $`128\times6\times11\times64`$ | 6 头，每头 64 维 |
| 门控前馈中间量 | $`128\times11\times1024`$ | 特征扩张，词元数不变 |
| 词表分数 | $`128\times11\times18`$ | 18 个候选字符 |
| 计分目标 | $`128\times10`$ | 每题 10 个下一词 |

这套小模型使用因果掩码、RoPE、前置 RMSNorm 和 SwiGLU。MiniGPT 是本书中教学模型的名字。它借鉴了多种解码器结构，没有声称复刻某个公开模型的所有配置。

<a name="count"></a>

## 动手数出一千多万个参数

设 $`D=384,F=1024,L=6,V=18`$。输入表和输出层权重独立，每份有 $`VD=6912`$ 个参数。每个块的四张注意力投影共 $`4D^2`$；两条扩张和一条压缩共 $`3DF`$；两次 RMSNorm 各有一个 $`D`$ 维增益。这里都没有偏置，RoPE 频率固定。

本节采用标准多头注意力，查询和键值头数相等。头宽乘头数就是 D，故查询、键、值和输出四份投影各有 $`D^2`$ 个权重。

```math
P_{\rm block}=4D^2+3DF+2D.
```

```math
4\times384^2=589\,824,\qquad
3\times384\times1024=1\,179\,648.
```

所以每个块有 $`589824+1179648+768=1770240`$ 个参数。六个块再加上输入输出表和最后一次归一化，

```math
P=LP_{\rm block}+2VD+D
=10\,635\,648.
```

运行后可以直接对照 `sum(p.numel() for p in net.parameters())`。若总数少了五个块，检查是否写成了 `[one_block] * 6`。这种写法会重复使用同一个对象，表面上有六次计算，参数却只有一份。若使用普通 Python 列表，框架又未必能发现其中模块，所以这里使用 `nn.ModuleList`。

<a name="torch"></a>

## 代码里的两条前向路线

`past` 的外层按网络层编号。`past[i]` 是第 i 层自己的 (K,V)，每个张量按批、头、缓存长度、头宽排列，层之间不能混用。

<!-- book:code:minigpt -->
<a name="code-minigpt"></a>

[查看源文件 `minigpt.py`](../../labs/solutions/minigpt.py)

```python
"""5.5 手写解码语言模型，复用 4.5 的 Block。所有输入行均无内部填充。"""
import torch
from torch import nn
from .block import Block, RMSNorm


class MiniGPT(nn.Module):
    def __init__(self, vocab, width, heads, hidden, layers):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, hidden) for _ in range(layers))
        self.final = RMSNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)

    def forward(self, ids, past=None):
        """ids 是 [B,Tnew] 的整数编号。每层有独立缓存，返回 logits 和新缓存。"""
        if past is not None and len(past) != len(self.blocks):
            raise ValueError("每层应各有一份缓存")
        x = self.embed(ids)
        new = []
        for i, layer in enumerate(self.blocks):
            x, kv = layer(x, None if past is None else past[i])
            new.append(kv)
        return self.readout(self.final(x)), new

    @torch.no_grad()
    def greedy(self, ids, steps, cache=True):
        """固定步数的贪心解码。返回包含原始提示的整个 token 张量。"""
        past = None
        for _ in range(steps):
            chunk = ids[:, -1:] if past is not None else ids
            logits, new = self(chunk, past)
            past = new if cache else None
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, nxt), dim=1)
        return ids
```

**预期输出 · 仅定义，不打印**

词表有 100 项，输入两条各含 3 个词元的序列。MiniGPT 返回 [2,3,100] 的分数和各层的新缓存，每个位置都有 100 个候选词的分数。
<!-- /book -->

训练时把完整的整数矩阵传给 `forward`，从第 0 层起计算，忽略第二个返回值。`final` 输出的每个位置与 `readout` 的同一套权重相乘，所以最后一轴从特征宽度变成词表大小。

推理时第一次也要输入完整提示。保存各层的新缓存，后面每一步只输入一个新编号。`past[i]` 与第 $`i`$ 个块配对。若误把同一个缓存交给所有层，只要层宽相同，形状就完全合法，但历史表示来自错误的深度。

关闭缓存，每轮都送完整前缀。打开缓存，首轮读提示，后续只送新增部分。两种模式对齐时比较同一个绝对位置的末行分数。

`greedy` 每轮取最后一行的最大编号，并把新编号接在原序列之后。示例为了逐位比较固定执行 `steps` 步。项目里的评测还会在第一次结束符处停止解码文本。固定步数的生成长度与实际有效回答长度要分别统计。

若分数为 `[2,3,100]`，取 `[:, -1, :]` 得 `[2,100]`，再用 `argmax(-1,keepdim=True)` 得 `[2,1]`。拼回三词输入得到 `[2,4]`。

<a name="objective"></a>

## 从十个分类目标得到一条损失

公式 $`x_{0:t}`$ 在这里包括下标 t。Python 要写 `x[:t+1]` 才能取到它，`x[:t]` 最后只到 t−1。

对一条长度 $`T`$ 的完整序列，目标从位置 1 开始，一共 $`T-1`$ 项。记真实下一词的编号为 $`x_{t+1}`$。固定数据后，负对数似然按有效位置取平均。

```math
\mathcal L=-\frac1{T-1}
\sum_{t=0}^{T-2}\log p_\theta(x_{t+1}\mid x_{0:t}).
```

若 18 个词的初始概率完全均匀，每个目标的损失为 $`\ln18\approx2.8904`$。一条算式 10 个目标的总损失约 28.904。若你打印的数字在 29 附近，先查归约方式，再怀疑梯度爆炸。

普通预训练里也给随机出现的操作数计分。例如刚看到开始符时，模型没有读到题目，无法确定第一个数字。即使它对所有算术结果都能算对，完整句子的平均损失也未必接近零。相反，若格式字符很容易猜，整体损失下降也不一定说明加法正确。这是第 9 章同时报告逐词损失和整题准确率的原因。

<a name="training"></a>

## 把训练程序拆成一次更新

下面是单批的最小写法。`ids` 是已经转换为整数的完整等长序列，数据在同一设备上。学习率调度和逐步记录见配套项目的 `train.py`。

```python
net.train()
opt.zero_grad(set_to_none=True)
logits, _ = net(ids)
pred = logits[:, :-1].flatten(0, 1)
goal = ids[:, 1:].reshape(-1)
loss = F.cross_entropy(pred, goal)
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(
    net.parameters(), 1.0, error_if_nonfinite=True)
opt.step()
```

<!-- book:result -->
**预期输出**

需要模型 net、优化器 opt 和一批编号 ids。每道算式有 10 个目标，128 道共 1280 个。词表有 18 项，所以 pred 形状为 [1280, 18]，goal 为 [1280]。训练时会更新一次参数，loss 保存平均损失，norm 保存裁剪前的梯度总长度，均不打印。
<!-- /book -->

第一行开启训练行为。清空上次梯度后，第二次反传不会无意中累加到上次结果。`flatten(0,1)` 合并批次与时间，留下最后一轴作为分类维。`clip_grad_norm_` 在反向完成后作用于全部参数，返回裁剪前的总范数，适合记入日志。

把 `[B,T,V]` 摊为 `[B*T,V]`，使类别处在第 1 轴。目标同步展成 `[B*T]`，忽略位置用同一个忽略编号标记，平均只计有效目标。

完整实例用 2700 道互不重复的无序加法题作为预训练题池，每步有放回地抽取 128 道，共 1000 步。处理了 128 万个计分位置，但独立题目数量仍是 2700。读实验报告时，看到“训练了多少词”要继续问它们来自多少不同的样本。

<a name="practice"></a>

## 怎样知道每一层真的接对了

优先写三项检查。其一，把一批词拆成前后两段，缓存版与整段版的 logits 要在容差内相符。其二，固定前缀只改最后一个词，前面位置不受影响。其三，从交叉熵反传，检查各层投影是否存在有限梯度。缓存一致并不能单独证明模型学到了加法。

`range(0,N-t,s)` 不取右端点，最后一个合法起点至多为 `N-t-1`。例如 N 等于 5、t 等于 3、步幅为 1，只有 0 和 1。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 11 个词包含开始和结束符。没有填充时，能得到多少个相邻目标？**

- A. 11
- B. 10
- C. 9

<details>
<summary>核对答案与理由</summary>

**B**　最后一行没有下一个词。前面 10 个位置都有预测任务。

</details>

**2. 把同一个块对象复制成列表的六项，最可能出什么错？**

- A. 网络不能前向
- B. 参数变成六份
- C. 六次计算共享参数

<details>
<summary>核对答案与理由</summary>

**C**　重复对象引用不会创建独立参数。逐次构造新的 Block 再放进 ModuleList。

</details>

**3. 为什么所有加法结果都对了，预训练损失仍可能大于零？**

- A. 还给随机操作数和其他词元计分
- B. 交叉熵下界是 1
- C. 训练需要关闭掩码

<details>
<summary>核对答案与理由</summary>

**A**　完整语言模型还要预测题目。第一个随机操作数在已知前缀下本来就不唯一。

</details>
<!-- /book -->

网页里先切出带目标的窗口。在 `labs/unit/minigpt.py` 写完整前向和固定步数贪心生成，然后运行 `python -m labs.check minigpt`。配套项目的模型直接复用以上实现。先阅读 [9.1 的数据与评测设计](design.md)，再决定是否在获准的算力环境复现实验。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-minigpt"></a>

#### 切出语言模型训练窗口

给一条词元流，按固定步长切完整窗口，每段输入长度为 t，目标比输入向后移一格。尾巴不够 t+1 项时丢弃。

- ids　非负整数序列。
- t、stride　正整数，分别是输入宽度和窗口步长。

返回 [所有输入窗口, 所有目标窗口]。没有完整窗口就返回 [[],[]]。

```python
def solve(ids, t, stride):
    # 最后一个输入也要有下一个真实词。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#minigpt/ide/minigpt)

**连续窗口**

输入　`[[0,1,2,3,4],2,2]`

输出　`[[[0,1],[2,3]],[[1,2],[3,4]]]`

后面仍需要一个目标。

<details>
<summary>逐步提示</summary>

1. 最后一个输入也要有下一个真实词。
2. 输入从 i 开始，目标从 i+1 开始，两者长度相同。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**连续窗口**

```json
{"input":[[0,1,2,3,4],2,2],"expected":[[[0,1],[2,3]],[[1,2],[3,4]]]}
```

后面仍需要一个目标。

**恰少一项**

```json
{"input":[[1,2],2,1],"expected":[[],[]]}
```

长度相同仍少一个标签。

**重叠**

```json
{"input":[[4,5,6,7],2,1],"expected":[[[4,5],[5,6]],[[5,6],[6,7]]]}
```

滑动步长独立于窗口大小。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(ids, t, stride):
    xs, ys = [], []
    for i in range(0,len(ids)-t,stride):
        xs.append(ids[i:i+t])
        ys.append(ids[i+1:i+t+1])
    return [xs, ys]
```

</details>

**完整手写任务**　补全 [labs/unit/minigpt.py](../../labs/unit/minigpt.py)，从 仓库或练习包根目录运行 `python -m labs.check minigpt`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Stanford CS336，Assignment 1](https://github.com/stanford-cs336/assignment1-basics) 提供将分词、模型、优化和实验拆开验收的思路，本节另建小词表和算术任务。
- [LLaMA，§2.2](https://arxiv.org/pdf/2302.13971) 说明前置归一化、SwiGLU 和旋转位置编码的组合。
- [PyTorch ModuleList](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html) 与 [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用于核对参数注册、分数输入和标签形状。参数量由随书实现逐项计算。

<!-- book:footer -->
---

← 上一节 [5.4 KV Cache 与 GQA](cache.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.6 语言模型架构与 MoE](moe.md) →
<!-- /book -->

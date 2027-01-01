# 5.6　读懂模型配置与混合专家网络

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-moe)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#moe)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#moe/ide)

建议先读　[4.5 Transformer Block](block.md)

<details>
<summary>本节目录</summary>

- [01　先分清架构、权重和模板](#files)
- [02　按轴推算一层权重与缓存](#budget)
- [03　怎样比较不同解码器](#families)
- [04　把一个前馈层改成一组专家](#route)
- [05　手算一条路由和它的梯度](#numbers)
- [06　参数可用量、激活量和通信量](#cost)
- [07　先按专家收集，再按原位置加回](#torch)
- [08　把配置和算子连起来](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

拿到一份模型配置，看到隐藏宽度是 1024，注意力有 16 个头。能直接断言每头宽度是 64 吗？先读两份真实配置，看看哪一步会算错。随后我们用三个小函数替换解码器里的前馈网络，理解混合专家怎样为每个词挑选计算路径。

<a name="files"></a>

## 先分清架构、权重和模板

`tie_word_embeddings=true` 表示输入查表和输出投影共享同一份权重。读取配置时也要核对实际模型实现，避免把同一张表计两次。

`hidden_size` 对应 D，`intermediate_size` 是前馈中间宽度，`num_attention_heads` 数查询头，`num_key_value_heads` 数键值头。

架构配置说明创建多少层、每层有哪些计算。权重文件保存训练出来的数字。分词器和对话模板规定字符串怎样变成这些层所接受的编号。使用同系列的名字，不能保证三个部分可以任意交换。

如果只想判断显存和投影形状，先读 `config.json`，不需要下载完整模型。选择两个明确的文本模型版本，按它们各自公开配置摘录几个数。

| 字段 | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---:|---:|
| `hidden_size` | 896 | 1024 |
| `num_hidden_layers` | 24 | 28 |
| `num_attention_heads` | 14 | 16 |
| `num_key_value_heads` | 2 | 8 |
| `head_dim` | 本配置未单列，按 896/14 得 64 | 128 |
| `intermediate_size` | 4864 | 3072 |
| `tie_word_embeddings` | true | true |

你可以用 [Qwen2.5-0.5B 的配置](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json) 和 [Qwen3-0.6B 的配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) 逐项复核。上表只描述这两个具体版本，训练复现还应记录仓库修订号。

第 4 章要求各头宽度加起来等于 $`D`$，这是教学模型的设计选择。第二份配置明确给出 $`d=128`$。查询宽度是 $`16\times128=2048`$，与残差通道的 1024 不同。查询投影先扩大宽度，输出投影再把各头的结果映射回 1024，残差仍可以相加。

<a name="budget"></a>

## 按轴推算一层权重与缓存

设每个值头也有 $`d`$ 个特征。每个词的输入是一个长度 $`D`$ 的行向量。以下写数学右乘形状，转成 `nn.Linear.weight` 时再交换两轴。

每个查询头输出 d 个数，拼接宽度为 $`H_qd`$。输出投影把它变回 D。减少键值头不会自动缩小查询头的拼接结果。

| 变换 | 权重形状 | 第二份配置中的尺寸 |
|---|---|---|
| 查询 | $`D\times H_qd`$ | $`1024\times2048`$ |
| 键 | $`D\times H_{kv}d`$ | $`1024\times1024`$ |
| 值 | $`D\times H_{kv}d`$ | $`1024\times1024`$ |
| 输出 | $`H_qd\times D`$ | $`2048\times1024`$ |

只数四张矩阵的元素，忽略偏置、额外归一化和其他模块。两张矩阵使用 $`H_q`$，两张使用 $`H_{kv}`$，所以总数为

```math
P_{\rm att}=2Dd(H_q+H_{kv}).
```

代入第二份配置得到 $`2\times1024\times128\times24=6\,291\,456`$。若套用第 4.2 节固定宽度、各头独立键值的 $`4D^2`$，只会得到 4,194,304。

再看每新增一个词的 KV 缓存，所有层都按相同布局、单样本、每元素两字节。第一份配置为 $`2\times24\times2\times64\times2=12288`$ 字节。第二份为 $`2\times28\times8\times128\times2=114688`$ 字节。换成二进制单位，分别是 12 KiB 和 112 KiB。模型名称中的参数量只差一个小档，缓存增长速度却可能相差很大。

<a name="families"></a>

## 怎样比较不同解码器

从结构上读一个新模型时，可以拿熟悉的 Block 做对照，依次检查位置、归一化、注意力头、前馈网络和权重共享。

| 例子 | 重点检查 | 对代码的影响 |
|---|---|---|
| GPT-2 | 学习得到的绝对位置嵌入 | 输入端加入位置向量，缓存时维护位置编号 |
| 初代 LLaMA | 前置 RMSNorm、RoPE、SwiGLU | 旋转发生在注意力内，前馈有并行投影 |
| 上表两份小型 Qwen 配置 | 查询头与 KV 头数量、是否显式给头宽 | 决定每张投影矩阵和每层缓存的形状 |
| Mixtral 8×7B | 每个词从八个前馈专家中挑两个 | 按词分发，收回结果后加权汇总 |

表中每一行只挑了一个或几个有辨识度的差异。具体实现还可能有滑动窗口、门控注意力、共享专家或混合层。以对应版本的配置和模型代码为准。

<a name="route"></a>

## 把一个前馈层改成一组专家

每个专家是一套前馈参数。路由器先给专家打分，每个位置只调用少数几个。总容量随专家数增加，每次实际用到的权重另算。

混合专家（Mixture of Experts，MoE）在这里指一个稀疏前馈层。把一批有效位置展平成 $`N`$ 行，每行是 $`D`$ 维特征。准备 $`E`$ 个专家 $`f_e`$，每个专家都能把一行 $`D`$ 维输入映射回 $`D`$ 维。另有一个小型路由器，决定每行调用哪几个专家。

```math
S=XW_r,\qquad
X\in\mathbb R^{N\times D},\qquad
W_r\in\mathbb R^{D\times E}.
```

第 $`i`$ 行有 $`E`$ 个路由分数，保留最大的 $`k`$ 项，索引集合记为 $`A_i`$。本节在入选的项上重新归一化。每个词都有自己的入选集合。

```math
g_{ie}=\frac{\exp S_{ie}}{\sum_{j\in A_i}\exp S_{ij}},
\quad e\in A_i.
```

```math
y_i=\sum_{e\in A_i}g_{ie}f_e(x_i).
```

归一化只沿入选专家轴。它和自注意力的权重有相似之处，但两次读取的对象不同。注意力读取其他位置的值，专家层把同一个位置交给不同非线性函数计算。

<a name="numbers"></a>

## 手算一条路由和它的梯度

给一个词的三个专家打分 $`[0,\ln3,-1]`$，取 $`k=2`$。选中编号 1 和 0，按这个顺序得到门值 $`[3/4,1/4]`$。设三个专家对当前词的标量输出分别是 2、6、100。

```math
y=\tfrac34\cdot6+\tfrac14\cdot2=5.
```

图中的列按专家编号排。先比较路由分数，选中编号 1 和 0，再看它们各自的输出。未入选的专家 2 即便能算出 100，这一轮的权重也是 0。把入选数量从 2 改成 1，只有专家 1 被保留，它的权重就变为 1，输出变为 6。

<!-- book:widget:moe -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/moe-1.png">
  <img src="../images/figures/moe-1.png" width="100%" alt="图 5.6-1　两个入选专家的输出如何合并">
</picture>

**图 5.6-1　两个入选专家的输出如何合并。** 路由器选中专家 0 和 1，归一化后的权重约为 25% 和 75%。它们的输出分别为 2 和 6，加权后得到 5。专家 2 的输出再大也没有参与这次求和。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#moe/numbers)
<!-- /book -->

回到选两个专家的情形。假设入选集合固定，且上游标量梯度为 1。把第 1.3 节的 Softmax 导数代入，任一入选分数的局部导数为

```math
\frac{\partial y}{\partial S_j}
=\sum_{e\in A}f_e(x)g_e(\mathbf1[e=j]-g_j)
=g_j(f_j(x)-y).
```

对编号 1 的导数是 $`0.75(6-5)=0.75`$，对编号 0 的导数是 $`0.25(2-5)=-0.75`$。这两项相加为 0，与所有分数同时平移不改变权重一致。

如果只选一个专家并且在这一项上重新归一化，门值恒为 1。固定选择时，主损失沿这条归一化门值路径给出的路由梯度是 0。实际的 Top-1 路由可以采用保留全体 Softmax 中被选项的概率、辅助损失等设计。求导时先写清具体定义。两个分数交换入选次序的边界上，离散选择本身也没有普通光滑导数。

展开后第一项 $`\sum_{e\in A} f_e g_e\mathbf1[e=j]`$ 在 j 入选时只剩 $`f_jg_j`$，第二项为 $`g_j\sum_{e\in A}f_eg_e=g_jy`$。相减得到 $`g_j(f_j-y)`$。

只选一位再归一时，$`e^{S_1}/e^{S_1}=1`$，固定选择下导数为零。若先对全部专家归一再取一项且不重归一，保留的权重仍依赖分数。

<a name="cost"></a>

## 参数可用量、激活量和通信量

假设一个门控专家含 $`3DF`$ 个权重，忽略偏置。每层存放 $`E`$ 份专家，另外还有 $`DE`$ 个路由参数。单个词只使用 $`k`$ 份专家的主要矩阵计算。

```math
P_{\rm store}=3EDF+DE,\qquad
P_{\rm token}=3kDF+DE.
```

取 $`D=4,F=8,E=3,k=2`$。每个专家有 96 个参数，路由器有 12 个，合计存放 300 个。单个词主要经过 204 个。若同一批不同的词选到了不同的专家，整个批次可能需要访问全部 300 个数。

把专家分别放在不同显卡上，还需要把每个词的向量送给入选专家，再把输出拿回来。假如 100 个词都选了同两个专家，其他设备就可能等待。观察每个专家接到的词数、实际耗时和丢弃率，往往比只看平均激活参数更有用。

若系统限制每个专家的容量，超额分配可能跳过专家分支，只走残差，也可能改派。统计吞吐时要核对实际处理和丢弃的数量。

<a name="torch"></a>

## 先按专家收集，再按原位置加回

<!-- book:code:moe -->
<a name="code-moe"></a>

[查看源文件 `moe.py`](../../labs/solutions/moe.py)

```python
"""5.6 教学用稀疏路由。每个专家都是从 D 到 D 的函数。"""
import torch


def route(x, logits, experts, k):
    """x: [N,D]，logits: [N,E]。返回输出、各专家接收次数、归一化门值。"""
    if logits.size(1) != len(experts) or not 1 <= k <= len(experts):
        raise ValueError("专家数量或 k 不合法")
    ids = torch.argsort(logits,dim=1,descending=True,stable=True)[:,:k]
    weight = logits.gather(1,ids).softmax(-1)
    out = torch.zeros_like(x)
    for i,expert in enumerate(experts):
        row,slot = (ids == i).nonzero(as_tuple=True)
        if row.numel():
            y = expert(x[row]) * weight[row,slot,None]
            out = out.index_add(0,row,y)
    count = torch.bincount(ids.flatten(),minlength=len(experts))
    return out,count,weight
```

**预期输出 · 仅定义，不打印**

有 3 个词元、4 个专家，每个词元选 2 个专家。route 返回混合输出、4 个专家各自接收的次数和 [3,2] 的权重表，接收次数合计为 6。
<!-- /book -->

`ids` 的形状是 $`[N,k]`$，每行存一个词选中的编号。对专家 $`i`$，`nonzero` 同时给出两列索引。`row` 是原词所在的行，`slot` 是这个专家在本行的第几个入选项。拿权重需要两个索引，返回结果只按原行号加回。

`ids=[[1,0],[1,2],[0,2]]` 中，专家 0 收到第 0 词的第二个槽和第 2 词的第一个槽。按这两个坐标取门值，再按词号累加，不能覆盖其他专家的贡献。

如果写成 `out[row] = y`，后处理的专家会盖掉前一个专家的贡献。小心另一种漏测方式。用 $`k=1`$ 时根本没有重叠，覆盖和相加正好等价。至少要有两个输出不同的专家同时选中。

`stable=True` 保留相等元素的原顺序。例如两行分数 (2,2,1)、(0,3,3)，降序各取首个，按原编号分别取 0 和 1。

`bincount` 对一维非负整数逐个编号计数。把路由编号展平后设 `minlength=E`，即使最后几个专家没人选，也会保留零。总数应等于有效位置数乘 k。

<a name="practice"></a>

## 把配置和算子连起来

先只实现路由。分数 `[N,E]` 变成编号和门值两张 `[N,k]` 表。再让每位专家原样返回输入，若选中权重之和为 1，合并后应复原 `[N,D]`。

涉及低秩适配的那一步留到 6.2 后做。现在只查投影的输入和输出宽度，特别留意分组查询时键值投影更窄。

**回看配置时逐项对照**。先在配置里找到这些字段，再用数值算出投影的实际形状。

| 字段 | 含义 | 影响 |
|---|---|---|
| `hidden_size` | 残差宽度 | 每个词的输入长度 |
| `intermediate_size` | 前馈宽度 | 门控分支的列数 |
| `num_attention_heads` | 查询头数 | 打分表的数量 |
| `num_key_value_heads` | 键值头数 | 缓存占用 |

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 模型宽度 1024，有 16 个查询头，配置另给每头 128 维。查询投影宽度是多少？**

- A. 64
- B. 1024
- C. 2048

<details>
<summary>核对答案与理由</summary>

**C**　16 × 128 = 2048，输出投影再映射回残差宽度。

</details>

**2. 三个专家输出 2、6、100，只选前两个，权重 1/4、3/4。结果是多少？**

- A. 5
- B. 6
- C. 27

<details>
<summary>核对答案与理由</summary>

**A**　只按入选专家的权重求和。100 对这一词没有贡献。

</details>

**3. 4 个有效词，每词选 2 个专家，不丢词。所有专家接收次数之和是多少？**

- A. 4
- B. 8
- C. 由专家输出决定

<details>
<summary>核对答案与理由</summary>

**B**　每个词恰好产生两次分发。负载均衡改变各专家的份额，合计次数不变。

</details>
<!-- /book -->

网页题练习一个词经过三个标量专家。PyTorch 练习在 `labs/unit/moe.py`，运行 `python -m labs.check moe`。测试用一条独立的稠密计算路线作对照，分别检查输出、路由分数梯度、每个专家收到的词数和同分时的次序。完成后，再从两份小模型配置手算一次 LoRA 加在查询投影上的参数量。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-moe"></a>

#### 按门控分数合并专家输出

单个词元有 E 个候选专家。选分数最高的 k 个，对选中者做稳定 Softmax，返回标量加权和及入选编号。并列时编号小者优先。

- s　路由分数，v　对应的专家标量输出。
- k　介于 1 和专家数之间。

返回 [加权和, 入选编号列表]，编号按分数降序。

```python
import math

def solve(s, v, k):
    # 把负分数和编号组成排序键。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#moe/ide/moe)

**两个专家**

输入　`[[0,1.0986122886681098,-1],[2,6,100],2]`

输出　`[5,[1,0]]`

选中者的概率为 3/4 与 1/4。

<details>
<summary>逐步提示</summary>

1. 把负分数和编号组成排序键。
2. 只对入选分数求归一化。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**两个专家**

```json
{"input":[[0,1.0986122886681098,-1],[2,6,100],2],"expected":[5,[1,0]]}
```

选中者的概率为 3/4 与 1/4。

**并列**

```json
{"input":[[2,2,2],[1,2,3],1],"expected":[1,[0]]}
```

同分优先第 0 个。

**极大分数**

```json
{"input":[[1000,0,1000],[2,6,4],2],"expected":[3,[0,2]]}
```

先减最大值。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(s, v, k):
    pick = sorted(range(len(s)), key=lambda i:(-s[i],i))[:k]
    w = [math.exp(s[i]-s[pick[0]]) for i in pick]
    y = sum(a*v[i] for a,i in zip(w,pick))/sum(w)
    return [y,pick]
```

</details>

**完整手写任务**　补全 [labs/unit/moe.py](../../labs/unit/moe.py)，从 仓库或练习包根目录运行 `python -m labs.check moe`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [GPT-2 文档](https://huggingface.co/docs/transformers/en/model_doc/gpt2) 与 [LLaMA 论文](https://arxiv.org/pdf/2302.13971) 用于对照位置处理和解码器块的差异。
- [Mixtral of Experts](https://arxiv.org/pdf/2401.04088) 说明稀疏前馈专家及每词路由。本节的三个标量专家是为求导而设的例子。
- [Switch Transformers](https://arxiv.org/abs/2101.03961) 讨论单专家路由和负载平衡。阅读时注意其门值定义与本节入选后归一化的区别。

<!-- book:footer -->
---

← 上一节 [5.5 从头训练 MiniGPT](minigpt.md)　·　[全书目录](../../README.md#contents)　·　下一节 [6.1 SFT 与多轮标签](sft.md) →
<!-- /book -->

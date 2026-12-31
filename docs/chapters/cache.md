# 5.4　KV Cache、预填充与分组查询

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-cache)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#cache)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#cache/ide)

建议先读　[4.2 多头注意力](heads.md)　·　[4.3 因果与填充掩码](mask.md)　·　[4.4 位置编码与 RoPE](rope.md)

<details>
<summary>本节目录</summary>

- [01　旧词为什么可以不变](#reason)
- [02　预填充和解码各做哪些事](#phases)
- [03　把一次缓存更新写成张量](#shape)
- [04　多个查询为什么能共用键和值](#gqa)
- [05　一条长对话要常驻多少键值](#bytes)
- [06　实现一次分组增量注意力](#torch)
- [07　时间复杂度和实际速度是两张账](#cost)
- [08　让错误落在具体的一个位置](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

模型读完 A、B、C 三个词，选出的下一个词是 D。此刻缓存里有几个词的键和值？要回答这个问题，先分清模型刚预测出的词和已经送进模型算过的词。

<a name="reason"></a>

## 旧词为什么可以不变

假设模型处于评估模式，关闭随机失活，参数和位置定义固定。先考虑只有一层的因果注意力。旧查询 $`q_i`$ 的可见范围是位置 0 到 $`i`$。在末尾追加一个位置 $`T\gt{}i`$，它既进不了旧行的分母，也进不了旧行的加权和。

```math
o_i=\sum_{j=0}^{i}
\frac{\exp s_{ij}}{\sum_{k=0}^{i}\exp s_{ik}}v_j.
```

每个旧位置的输入不变，旧的查询、键、值都不变，所以旧输出也不变。接着做按词元的前馈层和归一化，仍不会把新词信息传回旧词。逐层重复这个推理，就能说明每层旧位置的键和值可以复用。

这里有几个前提。若使用双向注意力，新词能进入旧词的可见范围。若改了系统提示、切换了 LoRA 权重，或让位置缩放随整段长度发生变化，旧向量也未必还适用。实际服务做前缀缓存时，要核对相同的词元前缀和模型配置。

<a name="phases"></a>

## 预填充和解码各做哪些事

假设已有三个提示词 A、B、C。预填充（prefill）一次读完它们。每一层算出三个位置的查询、键和值，并保存该层的键值。最后一行的词表分数可以立即选出 D。

第一次增量解码（decode）把刚才选出的 D 当作新输入。每层只需要计算 D 的新查询、新键和新值，先将新键值拼到历史末尾，再让 D 的查询和 A、B、C、D 的四个键匹配。D 的输出用来预测 E。

| 过程 | 本次真正输入 | 本次查询行数 | 注意力的键列数 | 得到的下一个词 |
|---|---|---|---|---|
| 预填充 | A、B、C | 3 | 3 | D |
| 增量第 1 步 | D | 1 | 4 | E |
| 增量第 2 步 | E | 1 | 5 | F |

缓存里不会提前出现 F。刚采出的词是一个整数编号，等到它作为下一次输入完成投影后，才会有自己的键和值。很多“总差一个位置”的错误来自把这两件事算成了同一步。

为什么通常不需要保存旧查询？新输出只读当前查询和全部可见键值。过去的查询不会再用于计算新行。每一层的参数和输入表示又都不同，所以每一层需要各自的键和值。

<a name="shape"></a>

## 把一次缓存更新写成张量

设已有 $`p`$ 个历史位置，新块有 $`t`$ 个位置。查询头数 $`H_q`$，键值头数 $`H_{kv}`$。先让查询、键、值的头宽都为 $`d`$。每个样本已处理的位置数相同，且没有填充。

| 对象 | 形状 |
|---|---|
| 新查询 | $`B\times H_q\times t\times d`$ |
| 新键或新值 | $`B\times H_{kv}\times t\times d`$ |
| 旧键或旧值 | $`B\times H_{kv}\times p\times d`$ |
| 拼好的键或值 | $`B\times H_{kv}\times(p+t)\times d`$ |
| 当前分数 | $`B\times H_q\times t\times(p+t)`$ |
| 当前输出 | $`B\times H_q\times t\times d`$ |

用一条序列演示，$`B=1`$。假设已经保存 $`p=3`$ 个位置，这次一起送入 $`t=2`$ 个新词。查询头有 $`H_q=4`$ 个，键值头有 $`H_{kv}=2`$ 个，每头宽度 $`d=8`$。两张新键表各有 2 行，每行 8 项。和旧键沿倒数第二轴拼接后，得到 $`[1,2,5,8]`$。每个查询头要读 5 个键，打分后得到 $`[1,4,2,5]`$，共 40 个分数。

两个新查询在全局位置 3 和 4，所以第一行只能看前 4 个键，第二行可看 5 个。若直接把两行和五列按左上角对齐，会重现 [4.3 的偏移错误](mask.md#offset)。

<a name="gqa"></a>

## 多个查询为什么能共用键和值

在普通多头注意力里，每个查询头配一套自己的键值。多查询注意力（MQA）让全部查询头共用一套。分组查询注意力（GQA）选取中间数量的键值头，一个组内的查询头共享同一个键值头。

令组大小 $`g=H_q/H_{kv}`$，要求它是正整数。按相邻头分组，查询头 $`h`$ 对应的键值头编号为

```math
b(h)=\left\lfloor\frac{h}{g}\right\rfloor.
```

若有四个查询头、两个键值头，映射为 $`[0,0,1,1]`$。第 0 头和第 1 头面对同一组键值，但它们的查询向量可以不同。假设键分别是 0、1，值是 2、8。第一个查询为 0，权重各半，输出 5。第二个查询为 $`\ln3`$，权重为 $`1/4,3/4`$，输出 6.5。**共享键和值仍允许不同的查询分配不同的权重。**

把键值张量按头简单重复两份可能得到 $`[0,1,0,1]`$。用 `repeat_interleave` 才按相邻组得到 $`[0,0,1,1]`$。具体模型可以用其他排列，关键是与训练和权重转换时的映射一致。

<a name="bytes"></a>

## 一条长对话要常驻多少键值

设模型有 $`L`$ 层，每个键或值标量占 $`s`$ 字节，已保存 $`T`$ 个位置。键和值各一张，先数一层再乘层数。

```math
M_{\rm KV}=2LBTH_{kv}ds.
```

回到 A、B、C。只算一条序列的一层。四个查询头共用两组键值，每个头宽 8，每个数占 2 字节。刚预测出 D 时，处理完的是 A、B、C。一个位置存 $`2\times2\times8=32`$ 个数，占 64 字节。三个位置合计 192 字节。

从第一排看这次送入什么，再往下看键和值已经存到哪里。切到“解码 1”，找到 D 第一次出现在缓存中的时刻。

<!-- book:widget:cache -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/cache-1.png">
  <img src="../images/figures/cache-1.png" width="100%" alt="图 5.4-1　预填充阶段写入的键和值">
</picture>

**图 5.4-1　预填充阶段写入的键和值。** 三个位置各保存一份键和一份值。每层有两个 KV 头，每头八个数，每个数占两字节，所以单样本每层占 3 × 2 × 2 × 8 × 2 = 192 字节。后续生成只需追加新位置。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#cache/bytes)
<!-- /book -->

解码第 1 步才把 D 送进去。此时缓存有四个位置，共 256 字节。查询只有 D 的一行，匹配的却是四列键。再预测出 E，仍要等下一步输入 E 才能把它的键值存起来。

还有一种配置也占 256 字节。仍然只存一条长度为 4 的序列，每头宽度 8，每个数占 2 字节。这次把层数从 1 加到 2，把键值头从 2 减到 1，乘积 $`LH_{kv}`$ 不变。单层有 $`4\times8=32`$ 个键元素和同样多的值元素，一共 64 个数。每个占 2 字节，所以一层 128 字节，两层正好 256 字节。

再看一个长序列。模型有 $`L=32`$ 层，单条序列长度 $`T=8192`$。每头宽 $`d=128`$，每个数占 $`s=2`$ 字节。只改变 KV 头数，比较裸存储量。

| 形式 | 查询头 | KV 头 | 键值缓存 |
|---|---|---|---|
| MHA | 32 | 32 | 4 GiB |
| GQA | 32 | 8 | 1 GiB |
| MQA | 32 | 1 | 128 MiB |

若键宽和值宽不同，把 $`2d`$ 换成 $`d_k+d_v`$。实际分配还与分页、量化元数据、批内填充、滑动窗口和共享前缀有关。这里算的是模型各层都采用相同全局注意力时的数据量，不能直接套到混合结构。

<a name="torch"></a>

## 实现一次分组增量注意力

<!-- book:code:cache -->
<a name="code-cache"></a>

[查看源文件 `cache.py`](../../labs/solutions/cache.py)

```python
"""5.4 单次增量计算。Q 的头数允许是 KV 头数的整数倍。"""
import torch
from .mask import allowed, masked_attention
from .rope import rotary


def cached_gqa(q, k, v, past=None):
    """三个输入只含新词。返回 [B,Hq,Tnew,dv] 以及未复制头的 (K,V) 缓存。"""
    hq, hk = q.size(1), k.size(1)
    if not hk or hq % hk or v.size(1) != hk:
        raise ValueError("每个 KV 头必须服务同样多的查询头")
    n = 0 if past is None else past[0].size(-2)
    q, k = rotary(q, n), rotary(k, n)
    if past is not None:
        k = torch.cat((past[0], k), -2)
        v = torch.cat((past[1], v), -2)
    valid = torch.ones(k.size(0), k.size(-2), dtype=torch.bool, device=k.device)
    mask = allowed(valid, q.size(-2))
    keys = k.repeat_interleave(hq // hk, dim=1)
    values = v.repeat_interleave(hq // hk, dim=1)
    out, _ = masked_attention(q, keys, values, mask)
    return out, (k, v)
```

**预期输出 · 仅定义，不打印**

缓存中已有 3 个词元，再输入 1 个新词元。cached_gqa 只返回新位置的注意力输出，更新后的键和值缓存都包含 4 个位置。
<!-- /book -->

`n` 使用旧键长度。对新查询和新键旋转时从 $`n`$ 开始，旧键保留入缓存时的角度。沿 `-2` 轴拼好历史，然后用当前查询数构造可见矩阵。最后返回的是未复制的键值，所以长期存储保留了 GQA 的节约。

为了清楚展示映射，代码在一次计算中把 KV 头复制到查询头数。优化内核可以直接从分组位置读取，不一定需要这份临时复制。`torch.cat` 也会反复申请新空间，实际服务常预分配或用分块管理缓存。

要检验正确性，取一段五个位置的固定输入，依次比较整段、分成 1+3+1 三块、逐词处理这三种方式。固定参数、精度和输入，先比较各位置的 logits。只检查最终词相同，可能漏过没有改变最大项的数值错误。

<a name="cost"></a>

## 时间复杂度和实际速度是两张账

没有缓存时，为预测下一个词而重算全部长度为 $`t`$ 的前缀，每层打分约涉及 $`t^2`$ 对位置。保留键值后，单次只需新查询和 $`t`$ 个键打分，约涉及 $`t`$ 对。若从固定短提示逐渐生成到长度 $`T`$，把每一步的工作加起来，

```math
\sum_{t=1}^T t^2=O(T^3),\qquad
\sum_{t=1}^T t=O(T^2).
```

这是对二次注意力部分的比较。缓存还省去了旧词的线性投影和前馈计算，同时引入读取历史的开销。短上下文时，框架调度和缓存复制可能占主导。第 9 章记录了教学模型固定提示、固定输出步数下的实测值。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 预填充有三个词，刚采出第四个词，还没把它喂回模型。缓存含几个位置？**

- A. 3
- B. 4
- C. 5

<details>
<summary>核对答案与理由</summary>

**A**　新词此时只有编号。它还没经过投影，所以缓存只有提示的三个位置。

</details>

**2. 8 个查询头、2 个 KV 头，采用相邻分组。查询头 5 用哪个 KV 头？**

- A. 0
- B. 1
- C. 5

<details>
<summary>核对答案与理由</summary>

**B**　每组 4 个查询头，编号 4 到 7 都对应第 1 个 KV 头。

</details>

**3. 一层有 4 个位置、1 个 KV 头、头宽 8，用每元素 2 字节。单样本需要多少字节？**

- A. 64
- B. 256
- C. 128

<details>
<summary>核对答案与理由</summary>

**C**　键和值各有 4 × 8 个元素，合计 64 个，每个 2 字节。

</details>
<!-- /book -->

<a name="practice"></a>

## 让错误落在具体的一个位置

网页先练按头分组和沿时间拼接。在 `labs/unit/cache.py` 补全完整函数，运行 `python -m labs.check cache`。若输出从第二块第一行开始偏离，先查位置偏移和缓存中键是否被转了第二次。若仅有部分头错，打印每个查询头使用的 KV 编号。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-cache"></a>

#### 给缓存中的查询头分配键值头

给出按 KV 头存储的标量历史、新块和查询头数。沿时间轴加入新块，再给每个查询头找对应的历史。相邻查询头共用一个 KV 头。

- past、new　每行一个 KV 头，每列一个时间位置。
- hq　查询头数，是 KV 头数的整数倍，至多 32。

按查询头顺序返回完整的数值历史。实际存储时无须保留这份重复结果。

```python
def solve(past, new, hq):
    # 每行把旧历史和新输入拼接。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#cache/ide/cache)

**两组共享**

输入　`[[[1,2],[3,4]],[[5],[6]],4]`

输出　`[[1,2,5],[1,2,5],[3,4,6],[3,4,6]]`

给 0、1 号查询使用同一行。

<details>
<summary>逐步提示</summary>

1. 每行把旧历史和新输入拼接。
2. 每个 KV 头为 hq // len(past) 个相邻查询头服务。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**两组共享**

```json
{"input":[[[1,2],[3,4]],[[5],[6]],4],"expected":[[1,2,5],[1,2,5],[3,4,6],[3,4,6]]}
```

给 0、1 号查询使用同一行。

**多查询单 KV**

```json
{"input":[[[1]],[[2,3]],2],"expected":[[1,2,3],[1,2,3]]}
```

每个查询使用同一份历史。

**不共享**

```json
{"input":[[[2],[4]],[[1],[3]],2],"expected":[[2,1],[4,3]]}
```

没有重复时保持原头顺序。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(past, new, hq):
    group = hq // len(past)
    return [past[h//group] + new[h//group] for h in range(hq)]
```

</details>

**完整手写任务**　补全 [labs/unit/cache.py](../../labs/unit/cache.py)，从 仓库或练习包根目录运行 `python -m labs.check cache`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Hugging Face，How caching works](https://huggingface.co/docs/transformers/en/cache_explanation) 说明每层缓存、增量输入和注意力掩码长度。
- [GQA 原论文，§2](https://arxiv.org/pdf/2305.13245) 给出多头、多查询与分组查询的关系。本节用相邻头映射说明一份缓存的具体读取顺序。
- [PyTorch 缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 的参考描述用于核对分组头的展开。教学代码自己显式构造非方阵掩码。

<!-- book:footer -->
---

← 上一节 [5.3 采样与束搜索](decode.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.5 从头训练 MiniGPT](minigpt.md) →
<!-- /book -->

# 4.3　因果掩码、填充与全空行

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 4 章　构建 Transformer](../../README.md#chapter-4)　·　[代码](#code-mask)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#mask)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#mask/ide)

建议先读　[4.2 多头注意力](heads.md)

<details>
<summary>本节目录</summary>

- [01　预测下一词时，当前位置能读自己吗](#why)
- [02　先在纸上画布尔矩阵](#grid)
- [03　为什么在 Softmax 之前屏蔽](#mass)
- [04　全空行为什么会产生 NaN](#empty)
- [05　批量广播与接口方向](#shapes)
- [06　已经缓存了三个词，再输入两个词](#offset)
- [07　自己写一次安全的注意力](#torch)
- [08　设计一次未来泄漏检查](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

把“我 喜欢 它”补成四个位置，在开头放一个填充符。读到“喜欢”时，左边的填充符没有内容，右边的“它”又恰好是要预测的答案。这一行究竟能读哪几个位置？

<a name="why"></a>

## 预测下一词时，当前位置能读自己吗

对角线 $`i=j`$ 表示当前位置读取自己。用当前位置预测下一词时，自己已经是已知输入，遮掉右边即可。

设训练句子是“我 喜欢 它”。在位置 0，模型读到“我”，要预测“喜欢”。在位置 1，模型读到“我 喜欢”，要预测“它”。同一批输入里确实放了未来词，训练时靠因果掩码控制可见性。

| 查询位置 | 可以参与加权的输入 | 该行预测的目标 |
|---|---|---|
| 0 | 我 | 喜欢 |
| 1 | 我、喜欢 | 它 |
| 2 | 我、喜欢、它 | 结束符，若数据附有结束符 |

给定已经看到的词，下一词的条件概率是 $`p_\theta(x_{i+1}\mid x_0,\ldots,x_i)`$。这里要区分两种“往后挪一格”。标签对齐让第 $`i`$ 行对第 $`i+1`$ 个词负责，因果掩码保证第 $`i+1`$ 个词的输入不能流到该行。两者同时存在。

在这个约定下允许看对角线。若把目标也放回同一行，模型只要复制当前词就能拿到很低的损失。若仅把对角线遮掉，却留下直接传递输入的残差路径，同样可能泄漏。

<a name="grid"></a>

## 先在纸上画布尔矩阵

令 $`i`$ 是查询位置，$`j`$ 是键位置，两者从 0 编号。$`C_{ij}=1`$ 表示顺序上允许查询读键。先按补齐后的四个位置画表，只看先后顺序。固定 $`i`$，所有 $`j\leq i`$ 都合法，于是得到下三角矩阵。

```math
C_{ij}=\mathbf 1[j\le i],\qquad
C=\begin{bmatrix}1&0&0&0\\1&1&0&0\\1&1&1&0\\1&1&1&1\end{bmatrix}.
```

补齐前有三个词。现在在“我”左边加一个占位符，得到四个位置“填充、我、喜欢、它”。有效向量 $`u=[0,1,1,1]`$ 用 0 标记填充，1 标记真词。先去掉填充键，即把第一列全部清空。我们还希望填充查询没有输出，所以也把相应行清空。本节采用后一条作为显式接口约定。

```math
M_{ij}=u_i C_{ij}u_j,\qquad
M=\begin{bmatrix}0&0&0&0\\0&1&0&0\\0&1&1&0\\0&1&1&1\end{bmatrix}.
```

从“喜欢”这一行读起。加了左填充，它的编号从 1 移到 2，对应表中第三行。按顺序本来能看 $`[1,1,1,0]`$，去掉最左边的填充键，得到 $`[0,1,1,0]`$。两个 1 分别对应“我”和“喜欢”。先让已缓存的位置数保持为 0。

短句要补齐才能成矩形。右填充把空格放在句末，左填充放在句首。合法键决定能读谁，合法查询决定哪些输出要保留，两个条件要分别检查。

<!-- book:widget:visibility -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/mask-1.png">
  <img src="../images/figures/mask-1.png" width="100%" alt="图 4.3-1　左填充和因果约束共同决定允许矩阵">
</picture>

**图 4.3-1　左填充和因果约束共同决定允许矩阵。** 沿“喜欢”所在行看，只能读“我”和“喜欢”。左侧填充列和右侧未来词都被挡住。最上面是填充查询，需单独处理整行不可读的情形。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#mask/grid)
<!-- /book -->

换成右填充，$`u=[1,1,1,0]`$。最后一行按先后顺序能读前三个词，但这一行本身没有有效查询。打开“仅挡键”，最后一行会从全零变成 $`[1,1,1,0]`$。只挡列仍会得到一个看起来很正常的向量。

单头输出被清空之后，带偏置的输出层、残差或位置编码仍可能让填充位置重新出现非零值。后续层仍需屏蔽填充键，算损失时也要排除无效目标。不要把某一层的零输出当作整条网络一直为零的保证。

<a name="mass"></a>

## 为什么在 Softmax 之前屏蔽

回到没有填充的三个词，假设“喜欢”这一行的未归一化分数为 $`s=[0,\ln 2,\ln 7]`$。前两项合法，最后一项属于未来。若先取指数，三个权重原料为 $`[1,2,7]`$。在三个位置上先归一化再把末位乘成零，会得到

```math
p_{\rm wrong}=[0.1,0.2,0],\qquad \sum_j p_{{\rm wrong},j}=0.3.
```

虽然最后一项已经是零，未来词仍通过分母影响了前两项。把 $`\ln 7`$ 换成 $`\ln 97`$，前两项会缩小到原来的十分之一。假设三个值都是 10，错误输出就从 3 变为 0.3。

正确顺序是只让合法键参与分母。令 $`\mathcal A_i`$ 为第 $`i`$ 行的可见键集合。当它非空时，

```math
p_{ij}=
\begin{cases}
\frac{\exp s_{ij}}{\sum_{k\in\mathcal A_i}\exp s_{ik}}&j\in\mathcal A_i,\\[0pt]
0&j\notin\mathcal A_i.
\end{cases}
```

本例变成 $`[1/3,2/3,0]`$，读取到 10。实现时可把非法分数替换为负无穷，因为 $`e^{-\infty}=0`$。若先做概率再屏蔽并重新归一化，精确算术下也能得到同一结果，但当非法分数极大时，合法概率可能早已在浮点计算中变为零。

合法分数为 0、未来分数为 1000。先归一化会算出约 $`(0,1)`$，事后删掉未来只剩零。先遮掉未来，合法项减自己的最大值，得到权重 1。

> 可见概率的分母也必须排除未来信息。只检查未来位置的最终权重为零，还不足以证明因果性。

<a name="empty"></a>

## 全空行为什么会产生 NaN

上面的第一行没有任何合法键，数学定义的分母为零。稳定 Softmax 还会先减行最大值。如果整行都是负无穷，就会算到 $`-\infty-(-\infty)`$。这时会出现 NaN，表示结果无法用正常数字表达。最后再乘零也消不掉它。

把负无穷改成一个相同的有限负数，会得到均匀分布。这个结果每行和为一、所有值都有限，却把根本不该读的内容平均了一遍。极大的负常数在半精度下还可能超出可表示范围。

这里作一个可检验的约定。有效查询必须有可见键。因填充产生的全空查询以全零权重和零输出返回。先把空行临时替换成一行有限的零分数，使 Softmax 前向和反向都有定义，算完再根据原来的布尔矩阵将失效位置清零。

负无穷减负无穷会产生 `NaN`，再乘零仍是 `NaN`。先把全空行换成有限值，归一后再把整行权重清零，避免反传读到非法中间量。

| 行 | Softmax 之前 | 临时概率 | 重置后 |
|---|---|---|---|
| 只有第一项可读 | $`[2,-\infty]`$ | $`[1,0]`$ | $`[1,0]`$ |
| 没有可见键 | $`[0,0]`$ | $`[1/2,1/2]`$ | $`[0,0]`$ |

空行是无效输入的一种约定，不能把它当作正常概率分布算熵。如果一个本应有效的查询没有任何合法键，应优先追查数据和位置偏移。

<a name="shapes"></a>

## 批量广播与接口方向

把一条样本的规则扩到多头。$`T_q`$ 表示本次查询数，$`T_k`$ 表示可用的全部键数。暂时让二者相同。

| 量 | 形状 | 哪些轴共享 |
|---|---|---|
| 原始分数 | $`B\times H\times T_q\times T_k`$ | 每个头独立 |
| 因果关系 | $`T_q\times T_k`$ | 样本和头共享 |
| 键有效位 | $`B\times1\times1\times T_k`$ | 同一样本的各头、各查询共享 |
| 查询有效位 | $`B\times1\times T_q\times1`$ | 同一查询沿键轴展开 |
| 最终允许位 | $`B\times1\times T_q\times T_k`$ | 各头共享 |

维数为 1 表示该轴上的各份数据使用同一条规则。这里的 `valid[:, None, None, :]` 把样本编号留在第一轴，键编号留在最后一轴。直接传 `[B,T]`，广播会从右端对齐，把 $`B`$ 和查询长度比较。恰巧 $`B=T`$ 时，代码能运行却给错了样本。

对齐 `[B,H,Q,K]` 时，键掩码写成 `[B,1,1,K]`，查询掩码写成 `[B,1,Q,1]`。直接放 `[B,K]` 会让 B 对到 Q，即使两个数碰巧相等也会选错样本。

还有一个不靠形状就能排查的陷阱。先把内部变量命名成 `keep`，全书约定真值代表允许。到了具体接口再翻译。

| 接口和布尔参数 | 真值的意思 | 应该传什么 |
|---|---|---|
| `scores.masked_fill(mask, -inf)` | 这个位置要替换 | `~keep` |
| `F.scaled_dot_product_attention` 的 `attn_mask` | 可以参加计算 | `keep` |
| `nn.MultiheadAttention` 的 `key_padding_mask` | 忽略这个键 | `~valid`，形状为 $`[B,T_k]`$ |

浮点型加法掩码又是一种约定。0 表示保持原分数，负无穷表示屏蔽。把布尔矩阵直接转成 0 与 1 的浮点数，只会给部分分数加 1。

<a name="offset"></a>

## 已经缓存了三个词，再输入两个词

已有三个历史词，新增两个查询。历史词不用重新输出，但仍要提供键和值。因此分数表只有两行、五列，行号 0 实际代表位置 3。

此时查询数为 2，键数为 5。第一个新查询的局部编号是 0，可它在整条序列中的位置是 3。它应当读到键 0、1、2、3。第二个查询可以读全部五个键。

```math
p=T_k-T_q=3,\qquad C_{ij}=\mathbf1[j\le p+i].
```

```math
C=\begin{bmatrix}1&1&1&1&0\\1&1&1&1&1\end{bmatrix}.
```

直接对一张两行五列的全一表取普通下三角，只留下 1 个和 2 个合法键。错误来自把“本次输入的第几个词”误当成“整段对话的第几个词”。本节代码假设查询正好是键序列的末尾一段。如果使用滑动窗口、每条样本的缓存长度不同，或把多条序列打包到一起，应比较真实位置和序列编号。

<a name="torch"></a>

## 自己写一次安全的注意力

<!-- book:code:mask -->
<a name="code-mask"></a>

[查看源文件 `mask.py`](../../labs/solutions/mask.py)

```python
"""4.3 统一约定 True 表示允许。失效查询的输出明确置零。"""
import math
import torch


def allowed(valid, nq):
    """valid 为 [B,Tk] 布尔张量，查询是键序列末尾 nq 项。输出 [B,1,nq,Tk]。"""
    nk = valid.size(1)
    if not (1 <= nq <= nk and valid.dtype == torch.bool):
        raise ValueError("请检查查询长度和有效位类型")
    pos = torch.arange(nk, device=valid.device)
    causal = pos[-nq:, None] >= pos[None, :]
    return (causal & valid[:, None, None, :]
            & valid[:, None, -nq:, None])


def masked_attention(q, k, v, keep):
    """输入为已拆头张量，keep 可广播到分数。返回加权输出与逐项权重。"""
    score = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    score = score.masked_fill(~keep, -torch.inf)
    safe = torch.where(keep.any(-1, keepdim=True), score, 0.0)
    weights = safe.softmax(-1).masked_fill(~keep, 0.0)
    return weights @ v, weights
```

**预期输出 · 仅定义，不打印**

一条序列有 3 个有效位置，三个位置都作查询。allowed 返回 [1,1,3,3] 的布尔表，第 2 个位置对应 [True,True,False]，看不到第 3 个位置。
<!-- /book -->

`pos[-nq:, None]` 取出最后几个全局编号，排成一列。和 `pos[None, :]` 逐项比较，得到每个查询对应的允许范围。`keep.any(-1, keepdim=True)` 沿最后一轴问“这一行有没有一个能读的键”，保留末尾的单例维方便广播。`torch.where` 先选出安全分数，避免让未定义运算进入计算图。

`pos[-2:,None]` 为 `[[3],[4]]`，与横排 0 到 4 比较。去掉无效键 0 后，两行分别允许 1 至 3、1 至 4。另试全空行，临时用 (0,0) 得 (0.5,0.5)，最后清成 (0,0)。

| 查询绝对位置 | 键 0（填充） | 键 1 | 键 2 | 键 3 | 键 4 |
|---|---|---|---|---|---|
| 3 | 禁止 | 允许 | 允许 | 允许 | 禁止 |
| 4 | 禁止 | 允许 | 允许 | 允许 | 允许 |

教学实现假定输入有效特征和打分在所用精度下有限。若输入本身已经出现 NaN，掩码并不通用地负责修复它。例如 $`0\times\mathrm{NaN}`$ 仍可能污染值向量的加权和。

<a name="practice"></a>

## 设计一次未来泄漏检查

只改动最后一个词的输入，同时保持其他位置、参数、位置编号和随机性不变。打开因果模式，比较两个输出除最后一行外的全部坐标。如果有差异，应检查掩码方向、归一化轴和跨时间的归一化操作。

再把一条样本完全填充，检查输出、行和和反向梯度。第三轮用带三个历史键的新查询比较缓存版和完整前向。三个测试分别检查信息泄漏、未定义计算和全局位置。

手写 `j <= nk - nq + i`。当键长 5、查询长 2，尚未考虑填充时两行应是 `11110` 和 `11111`。先验这两行再加批次和头轴。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 缓存 3 个历史词，当前块有 2 个新词。第一行应读几个键？**

- A. 1
- B. 4
- C. 5

<details>
<summary>核对答案与理由</summary>

**B**　当前块第一行在全局位置 3，可以读取三个历史词和自己。

</details>

**2. 全空行用同一个有限负数填充后直接做 Softmax，会得到什么？**

- A. 全零
- B. 一定产生 NaN
- C. 均匀分布

<details>
<summary>核对答案与理由</summary>

**C**　所有有限分数相等，相减后都是 0，所以每个指数都等于 1。还需要根据原始掩码清零。

</details>

**3. 所有未来位置的概率都为零，可以排除未来泄漏吗？**

- A. 还要检查其余位置是否依赖未来分数
- B. 可以
- C. 只检查形状就够了

<details>
<summary>核对答案与理由</summary>

**A**　归一化之后才清空未来项，会让未来分数继续影响分母。

</details>
<!-- /book -->

网页里先写只含 0、1 的允许矩阵。然后完成 `labs/unit/mask.py`，运行 `python -m labs.check mask`。手算一个只有两项的全空行，解释为什么返回全零可以和正常的 Softmax 行并存。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-mask"></a>

#### 构造可见矩阵

valid 是 0 和 1 组成的列表，1 表示有效词元。返回二维整数矩阵，行是查询、列是键。仅当两者都有效且没有看向未来时为 1。

- valid　每个位置是否有词，1 为有效，0 为填充。

返回 T 行 T 列的 0 或 1 整数表。

```python
def solve(valid):
    # 行是查询 i，列是键 j。先比较时间的先后。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#mask/ide/mask)

**左填充**

输入　`[[0,1,1]]`

输出　`[[0,0,0],[0,1,0],[0,1,1]]`

行是查询 i，列是键 j。先比较时间的先后。

<details>
<summary>逐步提示</summary>

1. 行是查询 i，列是键 j。先比较时间的先后。
2. 同时检查 i 和 j 的有效性。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**左填充**

```json
{"input":[[0,1,1]],"expected":[[0,0,0],[0,1,0],[0,1,1]]}
```

行是查询 i，列是键 j。先比较时间的先后。

**右填充**

```json
{"input":[[1,1,0]],"expected":[[1,0,0],[1,1,0],[0,0,0]]}
```

同时检查 i 和 j 的有效性。

**全空行**

```json
{"input":[[0,0]],"expected":[[0,0],[0,0]]}
```

同时检查 i 和 j 的有效性。

**中间空位**

```json
{"input":[[1,0,1]],"expected":[[1,0,0],[0,0,0],[1,0,1]]}
```

空行空列都要清零。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(valid):
    return [[int(i>=j and a and b) for j,b in enumerate(valid)]
            for i,a in enumerate(valid)]
```

</details>

**完整手写任务**　补全 [labs/unit/mask.py](../../labs/unit/mask.py)，从 仓库或练习包根目录运行 `python -m labs.check mask`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Transformer 原论文，§3.1 与 §3.2.3](https://arxiv.org/pdf/1706.03762#page=4) 说明解码器中遮挡未来位置和错位预测的配合。
- [PyTorch 缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 与 [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) 用来核对两套布尔参数的语义。空行置零是本节显式实现的约定。
- [Hugging Face 的缓存说明](https://huggingface.co/docs/transformers/en/cache_explanation) 解释新查询和历史键拼接后为何有不同的长度。

<!-- book:footer -->
---

← 上一节 [4.2 多头注意力](heads.md)　·　[全书目录](../../README.md#contents)　·　下一节 [4.4 位置编码与 RoPE](rope.md) →
<!-- /book -->

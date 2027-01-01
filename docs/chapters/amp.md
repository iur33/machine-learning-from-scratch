# 6.3　混合精度训练

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 6 章　微调与训练系统](../../README.md#chapter-6)　·　[代码](#code-amp)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#amp)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#amp/ide)

建议先读　[2.3 SGD 到 AdamW](adam.md)

<details>
<summary>本节目录</summary>

- [01　一把长度不同、刻度不同的尺](#format)
- [02　反向传播的两种损失](#range)
- [03　损失缩放为何能还原](#scale)
- [04　先还原还是先裁剪](#order)
- [05　一次真实更新中各部分放在哪](#loop)
- [06　静默错误与验收](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

给权重 1 加上 $`2^{-11}`$，把结果存成 FP16，读回来还是 1。换成 BF16 也一样。明明 BF16 能装下更大的数，为什么这次帮不上忙？先把「数字能有多大」和「相邻两个数字有多近」分开，再看训练时应该在哪一步放大梯度。

<a name="format"></a>

## 一把长度不同、刻度不同的尺

用十进制科学计数法写 $`1.234\times10^5`$，指数决定量级，有效数字决定同一量级下能分多细。浮点数把底换成 2。对有限的规格化数，写成

```math
x=(-1)^s(1+f)\,2^e,\qquad
f=\sum_{i=1}^{m}b_i2^{-i}
```

$`s`$ 是正负号，$`e`$ 是解码后的指数，$`m`$ 是存下来的小数位数，$`b_i`$ 只能取 0 或 1。前面的 1 在规格化数里不用存。除了这类数，格式还留出了零、次正规数、无穷和非数等编码。

二进制小数点右边的位权依次为一半、四分之一、八分之一，所以 $`1.011_2=1+1/4+1/8=1.375`$。指数决定整体缩放，小数位决定同一区间的刻度。

| 格式 | 符号位 | 指数位 | 小数位 $`m`$ | 1 到下一个更大数的距离 |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | $`2^{-23}`$ |
| FP16 | 1 | 5 | 10 | $`2^{-10}`$ |
| BF16 | 1 | 8 | 7 | $`2^{-7}`$ |

在区间 $`[1,2)`$，指数为 0，翻动最后一位正好改变 $`2^{-m}`$。到 $`[2,4)`$，每个数乘了 2，间距也翻倍。一块显存能存同样多的 FP16 和 BF16；前者在 1 附近更细，后者的指数范围接近 FP32。

把新增的量写成 $`2^{-k}`$。$`k`$ 每增加 1，增量就减半。先看 $`k=11`$，增量为 0.00048828125。FP16 在 1 右侧的间距为 $`2^{-10}`$，增量恰好是半格。FP32 有 23 位尾数字段，同样的增量能跨过 $`2^{23-11}=4096`$ 格。

<!-- book:widget:precision -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/amp-1.png">
  <img src="../images/figures/amp-1.png" width="100%" alt="图 6.3-1　同一个小增量在三种浮点格式中的舍入">
</picture>

**图 6.3-1　同一个小增量在三种浮点格式中的舍入。** 把 2 的负 11 次方加到 1 上。对 FP16，它恰好落在两个可表示数中间，按取偶规则舍入回 1。BF16 的间距更大，也舍入回 1。FP32 还能保留这次增量。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#amp/format)
<!-- /book -->

把 $`k`$ 调小到 9，增量变为刚才的 4 倍。$`2^{-9}`$ 是 FP16 在这里两个格子的宽度，能留下。对于 BF16，它只有四分之一格，舍回 1。把 $`k`$ 调成 11，FP16 刚好在两格中点，采用「就近舍入，中点取偶」时选择末位为 0 的 1。这里说的增量丢失发生在**加完再存**这一步，单独存 $`2^{-11}`$ 并不难。

FP16 在 1 右边的下一格为 $`1+2^{-10}`$，中点为 $`1+2^{-11}`$。按就近且平局取偶，保留小数末位为 0 的 1，舍掉末位为 1 的邻居。

<a name="range"></a>

## 反向传播的两种损失

这里暂用 2.2 的数学右乘 $`Y=XW`$。若拿 6.2 的库权重对照，先把它转置成输入宽乘输出宽的形式。

设一个线性层输入 $`X\in\mathbb R^{B\times D}`$，右乘权重 $`W\in\mathbb R^{D\times K}`$，上游梯度 $`G\in\mathbb R^{B\times K}`$。根据 [矩阵反传](bp.md)，每个参数的梯度是一个跨样本求和。

```math
\nabla_W L=X^\top G,\qquad
(\nabla_W L)_{jk}=\sum_{b=1}^B X_{bj}G_{bk}
```

$`X^\top`$ 把同一个输入特征的所有样本排成一行，与输出 $`k`$ 的误差信号逐项相乘。最后是 $`D\times K`$，与被更新的参数对齐。现在看看这个计算的前后两端。

**上游信号先变成了零。** FP16 最小正规格化数是 $`2^{-14}`$，保留次正规数时最小正值为 $`2^{-24}`$。假设某个信号为 $`2^{-28}`$，直接按最邻近舍入存进 FP16 会变成 0。之后就算在 FP32 中求和，也已经丢掉了这一项。有的内核对次正规数还会直接清零。

**更新在加法时消失。** 设权重是 1，优化器计划加 $`2^{-12}`$。梯度本身可以表示，更新完却被舍回 1。保持一份更高精度的参数参与优化器更新，能积累许多这样的小步。放大损失后再原样还原，对这个加法问题没有直接帮助。

一种常见安排是保留 FP32 权重，用低精度做部分前反向计算，把梯度还原后以高精度更新，再让下一步读取新权重。实际是否另存副本要看实现。

另一个方向也要看。FP16 最大有限值是 65504。如果前向矩阵运算已经产生了无穷，指望把反向的缩放倍数调小就能救回原分数，通常行不通。先在前向逐层找第一个非有限值，检查输入、掩码和归一化。

<a name="scale"></a>

## 损失缩放为何能还原

对同一次更新选择正标量 $`S`$，在这次反传中把它当常数。反传从 $`L'=SL`$ 开始。对任意中间张量 $`H`$，用链式法则把最上游的一步单独抽出来。

```math
\frac{\partial L'}{\partial H}
=\frac{\partial L'}{\partial L}\frac{\partial L}{\partial H}
=S\frac{\partial L}{\partial H}
```

于是梯度在流经低精度区域**之前**就被放大。刚才的 $`2^{-28}`$ 乘 $`2^{15}`$ 得 $`2^{-13}`$，进入 FP16 的正常范围。最终在更高精度里除以 $`2^{15}`$，可以恢复到原量级。等它已经舍成零再放大就来不及了。

这是实数计算中的等式。机器上会有舍入。$`S`$ 太大会把原本不大的梯度推到溢出区。动态缩放器在发现非有限梯度时跳过这次参数更新并减小倍数，连续多次稳定后才试着增大。倍数也可能低于 1。

<a name="order"></a>

## 先还原还是先裁剪

设真实梯度为 $`(3,4)`$，缩放倍数 8，允许的全局范数上限 $`c=2.5`$。全局裁剪给所有张量乘同一个比例，超过上限时改变长度，保持方向。

把所有参数梯度想成首尾接成一个长向量。各张量平方和相加再开方，得到全局二范数。用同一系数缩放各块，防止某次异常梯度造成大跳动。

```math
u(g)=g\min\left(1,\frac{c}{\lVert g\rVert_2}\right)
```

零向量直接保留。正常顺序先将 $`(24,32)`$ 还原为 $`(3,4)`$，范数为 5，乘 $`0.5`$ 得 $`(1.5,2)`$。如果先裁了缩放后的梯度，得到 $`(1.5,2)`$ 后还要除以 8，最后只有 $`(0.1875,0.25)`$。实际步长会随动态缩放倍数变化。

<!-- book:code:amp -->
<a name="code-amp"></a>

[查看源文件 `amp.py`](../../labs/solutions/amp.py)

```python
"""6.3 一次更新中仅还原一次缩放。教学用纯函数，不代替生产训练的 GradScaler。"""
import math
import torch


def unscale_clip(scaled, scale, limit):
    """scaled 为同设备浮点张量列表。还原后按全局 L2 范数裁剪。溢出返回 None，不改输入。"""
    if not scaled or not (math.isfinite(scale) and scale > 0 and
                          math.isfinite(limit) and limit > 0):
        raise ValueError("检查梯度、缩放与阈值")
    parts = [g.double() / scale for g in scaled]
    length = torch.cat([g.flatten() for g in parts]).norm()
    if not torch.isfinite(length):
        return None
    factor = limit / length if length > limit else 1.
    return [(v * factor).to(g.dtype) for v, g in zip(parts, scaled)]


def combine_means(means, counts):
    """各微批平均损失 [M] 与有效标签数 [M]，返回所有有效词元的平均损失。"""
    if means.shape != counts.shape or (counts <= 0).any():
        raise ValueError("只传入有效词元数为正的微批")
    return (means * counts).sum() / counts.sum()
```

**预期输出 · 仅定义，不打印**

两个微批的平均损失为 1 和 3，有效词元数为 3 和 1。combine_means 按词元数加权，返回的平均损失为 1.5。
<!-- /book -->

`double()` 在练习里是为了让你单独研究运算次序。实训不会为了裁剪把所有梯度复制为双精度并拼在一起。`None` 表示这一次不能安全地更新参数。`combine_means` 则解决每个微批的有效词数不同的问题。

回忆 [SFT 的分母](sft.md#multi)。若微批 $`i`$ 含 $`c_i`$ 个目标，平均损失为 $`L_i`$，一次有效更新的目标为

```math
L=\sum_i \frac{c_i}{\sum_j c_j}L_i
```

每个微批按自己的份额反传。参数梯度会相加，前一批的计算图不必一直保留。所有微批共用同一 $`S`$，累积完成后统一还原。若中途把已经还原的梯度和下一批仍放大的梯度直接相加，就找不到一个共同的除数了。

显存不够时分微批反传。`backward()` 累加到已有梯度，一轮累积内保持同一缩放倍数，最后才统一还原、检查、裁剪和更新。

<a name="loop"></a>

## 一次真实更新中各部分放在哪

下面是单卡 CUDA 训练的调用顺序。假定模型主参数为 FP32，每个 `batches` 元素是一个非空微批，提前准备好有效标签总数 `total`。`sum_loss` 返回该微批有效目标的损失**总和**。缩放器在循环外创建，保留上一次估出的倍数。

```python
import torch

dtype = torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

def update(model, optimizer, batches, total, sum_loss):
    if total <= 0:
        raise ValueError("缺少有效目标")
    optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        with torch.autocast("cuda", dtype=dtype):
            loss = sum_loss(model, batch) / total
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

<!-- book:result -->
**预期输出**

这里只创建缩放器、定义函数。实际训练需要 CUDA、模型、优化器、微批和损失求和函数。若缩放倍数为 8，梯度 [24, 32] 先还原成 [3, 4]，再按代码的上限 1 裁到约 [0.6, 0.8]。发现无穷或非数梯度时跳过更新。函数不打印，正常返回 None。
<!-- /book -->

自动混合精度（AMP）按算子选择计算类型。矩阵乘法可以用较低精度，部分归约保留较高精度。把反传放在自动转换区域外。对于同一个优化器，每次更新只显式还原一次。调用 `scaler.step` 时它知道已经还原过，并检查这一步能否执行。

若第 i 批有 $`c_i`$ 个有效目标，批均值为 $`L_i`$，总均值为 $`\sum_i c_iL_i/\sum_i c_i`$。两批各有 1 和 3 个词时，权重为四分之一和四分之三。

第 9 章在支持 BF16 的设备上用了 FP32 参数与 BF16 自动转换。BF16 表示范围宽，常规训练往往不需要动态损失缩放。它仍可能出现非有限值，也不会自动把参数、梯度和优化器状态全部变成两字节。

<a name="practice"></a>

## 静默错误与验收

比较一次更新前后的参数差，不能只看打印出的损失。缩放器连续跳步时，模型可能始终停在原处，按批次运行的学习率调度却已经走完。记录实际更新次数、裁剪前的还原范数、缩放倍数和有限性，按实际更新推进相应调度。

先在网页写还原与裁剪，然后补 `labs/unit/amp.py`，运行 `python -m labs.check amp`。把向量拆到两个参数张量上，两块应共用一个比例。换掉其中一块为无穷，检查整次更新能否被拒绝。最后解释为什么单独存一个很小的数与把它加到很大的数上是两个问题。

本地题同时检查多张量的全局范数、非有限值和批次权重。先用梯度 3、4 验证总范数为 5，再给一项无穷值，检查 `unscale_clip` 是否返回 `None`，原始输入应保持不变。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 在 1 附近，哪种 16 位格式相邻刻度更细？**

- A. FP16
- B. BF16
- C. 完全一样

<details>
<summary>核对答案与理由</summary>

**A**　FP16 有 10 位小数字段，BF16 有 7 位。在同一规格化量级上前者的间隔更小。

</details>

**2. 真实梯度 (3,4)，缩放 8 倍，阈值 2.5。正确结果是？**

- A. (2.5,2.5)
- B. (1.5,2)
- C. (0.1875,0.25)

<details>
<summary>核对答案与理由</summary>

**B**　先还原，再按全局长度 5 乘以一半。第三个结果是先裁剪后还原。

</details>

**3. 一个梯度保存为低精度时已经成了 0，事后放大它能找回信息吗？**

- A. 提高学习率即可
- B. 能，转回双精度即可
- C. 不能，应在反传起点就放大

<details>
<summary>核对答案与理由</summary>

**C**　事后放大的零仍为零，梯度需要在有信息时就处于可表示范围内。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-amp"></a>

#### 还原梯度再裁剪

给出已缩放的一维梯度、正缩放倍数、正阈值。先还原，若向量的二范数超出阈值，整体等比缩小到阈值。不要对每个元素分别裁剪。

- g · 有限缩放梯度
- scale · 还原时的除数
- limit · 全局二范数上限

保持形状与方向的浮点数列表。

```python
import math

def solve(g, scale, limit):
    # 先除 scale，再算长度。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#amp/ide/amp)

**三四五比例**

输入　`[[24,-32],8,2.5]`

输出　`[1.5,-2]`

原范数为 5。

<details>
<summary>逐步提示</summary>

1. 先除 scale，再算长度。
2. 长度为零也属于未超限，不要除以零。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**三四五比例**

```json
{"input":[[24,-32],8,2.5],"expected":[1.5,-2]}
```

原范数为 5。

**小梯度**

```json
{"input":[[6,8],10,2],"expected":[0.6,0.8]}
```

还原后长度只有 1。

**零向量**

```json
{"input":[[0,0,0],32,1],"expected":[0,0,0]}
```

零梯度不需要放大。

**小于一的缩放**

```json
{"input":[[0.5],0.5,0.5],"expected":[0.5]}
```

除数也可能小于 1。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(g, scale, limit):
    v = [x/scale for x in g]
    size = math.sqrt(sum(x*x for x in v))
    return [x*limit/size for x in v] if size>limit else v
```

</details>

**完整手写任务**　补全 [labs/unit/amp.py](../../labs/unit/amp.py)，从 仓库或练习包根目录运行 `python -m labs.check amp`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) 的第 3 节区分高精度权重副本、损失缩放和算术精度。
- [PyTorch 的 AMP 说明](https://docs.pytorch.org/docs/stable/amp.html) 用于核对算子自动转换、下溢和缩放倍数的适用范围。
- [PyTorch 混合精度示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 用于核对梯度累积、还原、裁剪和更新的先后次序。上面额外考虑了每个微批有效标签数不同的情况。

下一节把「用什么类型做乘法」和「怎样把一大批权重存小」分开，进入 [量化与 QLoRA](quant.md)。

<!-- book:footer -->
---

← 上一节 [6.2 LoRA](lora.md)　·　[全书目录](../../README.md#contents)　·　下一节 [6.4 量化、NF4 与 QLoRA](quant.md) →
<!-- /book -->

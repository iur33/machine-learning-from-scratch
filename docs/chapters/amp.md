# 混合精度训练

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#amp) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#amp/ide) · [手写接口](../../labs/unit/amp.py) · [参考实现](../../labs/solutions/amp.py) <!-- handbook-navigation -->

给权重 1 加上 $2^{-11}$，把结果存成 FP16，读回来还是 1。换成 BF16 也一样。明明 BF16 能装下更大的数，为什么这次帮不上忙？先把「数字能有多大」和「相邻两个数字有多近」分开，再看训练时应该在哪一步放大梯度。

<!-- widget:precision -->

## 一把长度不同、刻度不同的尺 {#format}

用十进制科学计数法写 $1.234\times10^5$，指数决定量级，有效数字决定同一量级下能分多细。浮点数把底换成 2。对有限的规格化数，写成

$$
x=(-1)^s(1+f)\,2^e,\qquad
f=\sum_{i=1}^{m}b_i2^{-i}
$$

$s$ 是正负号，$e$ 是解码后的指数，$m$ 是存下来的小数位数，$b_i$ 只能取 0 或 1。前面的 1 在规格化数里不用存。除了这类数，格式还留出了零、次正规数、无穷和非数等编码。

| 格式 | 符号位 | 指数位 | 小数位 $m$ | 1 到下一个更大数的距离 |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | $2^{-23}$ |
| FP16 | 1 | 5 | 10 | $2^{-10}$ |
| BF16 | 1 | 8 | 7 | $2^{-7}$ |

在区间 $[1,2)$，指数为 0，翻动最后一位正好改变 $2^{-m}$。到 $[2,4)$，每个数乘了 2，间距也翻倍。一块显存能存同样多的 FP16 和 BF16；前者在 1 附近更细，后者的指数范围接近 FP32。

在上图把 $k$ 调为 9。$2^{-9}$ 是 FP16 在这里两个格子的宽度，能留下。对于 BF16，它只有四分之一格，舍回 1。把 $k$ 调成 11，FP16 刚好在两格中点，采用「就近舍入，中点取偶」时选择末位为 0 的 1。这里说的增量丢失发生在**加完再存**这一步，单独存 $2^{-11}$ 并不难。

## 反向传播的两种损失 {#range}

设一个线性层输入 $X\in\mathbb R^{B\times D}$，右乘权重 $W\in\mathbb R^{D\times K}$，上游梯度 $G\in\mathbb R^{B\times K}$。根据 [矩阵反传](https://iur33.github.io/dl-posttraining-handbook/#bp)，每个参数的梯度是一个跨样本求和。

$$
\nabla_W L=X^\top G,\qquad
(\nabla_W L)_{jk}=\sum_{b=1}^B X_{bj}G_{bk}
$$

$X^\top$ 把同一个输入特征的所有样本排成一行，与输出 $k$ 的误差信号逐项相乘。最后是 $D\times K$，与被更新的参数对齐。现在看看这个计算的前后两端。

**上游信号先变成了零。** FP16 最小正规格化数是 $2^{-14}$，保留次正规数时最小正值为 $2^{-24}$。假设某个信号为 $2^{-28}$，直接按最邻近舍入存进 FP16 会变成 0。之后就算在 FP32 中求和，也已经丢掉了这一项。有的内核对次正规数还会直接清零。

**更新在加法时消失。** 设权重是 1，优化器计划加 $2^{-12}$。梯度本身可以表示，更新完却被舍回 1。保持一份更高精度的参数参与优化器更新，能积累许多这样的小步。放大损失后再原样还原，对这个加法问题没有直接帮助。

另一个方向也要看。FP16 最大有限值是 65504。如果前向矩阵运算已经产生了无穷，指望把反向的缩放倍数调小就能救回原分数，通常行不通。先在前向逐层找第一个非有限值，检查输入、掩码和归一化。

## 损失缩放为何能还原 {#scale}

对同一次更新选择正标量 $S$，在这次反传中把它当常数。反传从 $L'=SL$ 开始。对任意中间张量 $H$，用链式法则把最上游的一步单独抽出来。

$$
\frac{\partial L'}{\partial H}
=\frac{\partial L'}{\partial L}\frac{\partial L}{\partial H}
=S\frac{\partial L}{\partial H}
$$

于是梯度在流经低精度区域**之前**就被放大。刚才的 $2^{-28}$ 乘 $2^{15}$ 得 $2^{-13}$，进入 FP16 的正常范围。最终在更高精度里除以 $2^{15}$，可以恢复到原量级。等它已经舍成零再放大就来不及了。

这是实数计算中的等式。机器上会有舍入。$S$ 太大会把原本不大的梯度推到溢出区。动态缩放器在发现非有限梯度时跳过这次参数更新并减小倍数，连续多次稳定后才试着增大。倍数也可能低于 1。

## 先还原还是先裁剪 {#order}

设真实梯度为 $(3,4)$，缩放倍数 8，允许的全局范数上限 $c=2.5$。全局裁剪给所有张量乘同一个比例，超过上限时改变长度，保持方向。

$$
u(g)=g\min\left(1,\frac{c}{\lVert g\rVert_2}\right)
$$

零向量直接保留。正常顺序先将 $(24,32)$ 还原为 $(3,4)$，范数为 5，乘 $0.5$ 得 $(1.5,2)$。如果先裁了缩放后的梯度，得到 $(1.5,2)$ 后还要除以 8，最后只有 $(0.1875,0.25)$。实际步长会随动态缩放倍数变化。

<!-- code:amp -->

`double()` 在练习里是为了让你单独研究运算次序。实训不会为了裁剪把所有梯度复制为双精度并拼在一起。`None` 表示这一次不能安全地更新参数。`combine_means` 则解决每个微批的有效词数不同的问题。

回忆 [SFT 的分母](https://iur33.github.io/dl-posttraining-handbook/#sft/multi)。若微批 $i$ 含 $c_i$ 个目标，平均损失为 $L_i$，一次有效更新的目标为

$$
L=\sum_i \frac{c_i}{\sum_j c_j}L_i
$$

每个微批按自己的份额反传。参数梯度会相加，前一批的计算图不必一直保留。所有微批共用同一 $S$，累积完成后统一还原。若中途把已经还原的梯度和下一批仍放大的梯度直接相加，就找不到一个共同的除数了。

## 一次真实更新中各部分放在哪 {#loop}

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

自动混合精度（AMP）按算子选择计算类型。矩阵乘法可以用较低精度，部分归约保留较高精度。把反传放在自动转换区域外。对于同一个优化器，每次更新只显式还原一次。调用 `scaler.step` 时它知道已经还原过，并检查这一步能否执行。

第 9 章在支持 BF16 的设备上用了 FP32 参数与 BF16 自动转换。BF16 表示范围宽，常规训练往往不需要动态损失缩放。它仍可能出现非有限值，也不会自动把参数、梯度和优化器状态全部变成两字节。

## 静默错误与验收 {#practice}

比较一次更新前后的参数差，不能只看打印出的损失。缩放器连续跳步时，模型可能始终停在原处，按批次运行的学习率调度却已经走完。记录实际更新次数、裁剪前的还原范数、缩放倍数和有限性，按实际更新推进相应调度。

先在网页写还原与裁剪，然后补 `labs/unit/amp.py`，运行 `python -m labs.check amp`。把向量拆到两个参数张量上，两块应共用一个比例。换掉其中一块为无穷，检查整次更新能否被拒绝。最后解释为什么单独存一个很小的数与把它加到很大的数上是两个问题。

<!-- widget:questions -->

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) 的第 3 节区分高精度权重副本、损失缩放和算术精度。
- [PyTorch 的 AMP 说明](https://docs.pytorch.org/docs/stable/amp.html) 用于核对算子自动转换、下溢和缩放倍数的适用范围。
- [PyTorch 混合精度示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 用于核对梯度累积、还原、裁剪和更新的先后次序。上面额外考虑了每个微批有效标签数不同的情况。

下一节把「用什么类型做乘法」和「怎样把一大批权重存小」分开，进入 [量化与 QLoRA](https://iur33.github.io/dl-posttraining-handbook/#quant)。

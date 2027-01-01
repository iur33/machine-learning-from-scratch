# 6.2　LoRA 低秩适配

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 6 章　微调与训练系统](../../README.md#chapter-6)　·　[代码](#code-lora)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#lora)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#lora/ide)

建议先读　[4.1 Self-Attention](attention.md)　·　[2.2 反向传播与计算图](bp.md)

<details>
<summary>本节目录</summary>

- [01　先弄清矩阵的秩](#rank)
- [02　分解的是哪一个矩阵](#factor)
- [03　前向计算与权重合并](#forward)
- [04　低秩到底省了多少](#budget)
- [05　反向传播与首步梯度](#backward)
- [06　手算两次反传](#steps)
- [07　从线性层接回注意力](#torch)
- [08　排查与手写练习](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

4.1 节的注意力头已经会读上下文。如果想让它学会新的匹配方式，需要改动投影矩阵中的每个参数吗？我们从矩阵的秩开始，给原来的线性层加一条可以单独训练的分支。

<a name="rank"></a>

## 先弄清矩阵的秩

每个输入样本和每个输出单元的权重都横放。为让两行能做内积，前向写 $`XW^\top`$。后文的转置都沿用这个约定。

想象一条把 3 个输入特征变成 2 个输出特征的线性层。微调前后，第一条输出规则需要增加“第一个特征，加两倍第二个特征，再减第三个特征”。第二条输出规则刚好需要减掉同一个量。要保存这种变化，两条完整的规则就有了重复。

把这两条变化写成矩阵的两行。为了看得清楚，先沿用 PyTorch 的权重存储方向，**每行对应一个输出单元**。输入仍按行排放。

```math
\Delta W=
\begin{bmatrix}
1&2&-1\\[0pt]
-1&-2&1
\end{bmatrix}
```

### 有几条互相独立的方向？

第二行等于第一行乘 $`-1`$，所以只需要保存第一行和两个组合系数。一般地，如果一组行向量中没有任何一行能由其他行线性组合得到，就称它们线性无关。一个矩阵最多能取出多少条线性无关的行，这个数就是它的**秩**。用列来数也会得到相同的结果。

上面的矩阵有两个非零行，但秩为 1。全零矩阵的秩为 0。对于 $`m\times n`$ 矩阵，秩最多是 $`\min(m,n)`$。矩阵里有多少个非零元素，并不能直接告诉你秩有多大。

### 从秩 1 到秩 2

换一个例子。把 $`[1,0,1]`$ 和 $`[0,1,1]`$ 当作两个基础方向。它们互不成比例，彼此独立。第三行 $`[1,1,2]`$ 正好是前两行相加。

```math
\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
=
\underbrace{\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}}_{\text{组合系数 }B}
\underbrace{\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}}_{\text{基础方向 }A}
```

第三行没有引入独立方向，所以矩阵的秩为 2。右边有 12 个数，反而多于左边的 9 个数。这个例子用来解释分解存在的原因。究竟能否节省参数，稍后要单独算账。

<a name="factor"></a>

## 分解的是哪一个矩阵

把预训练线性层的权重记作 $`W_0`$，设输入宽度为 $`d_{\rm in}`$，输出宽度为 $`d_{\rm out}`$。如果进行全参数微调，训练结束后权重变成 $`W'`$，两者相差 $`\Delta W=W'-W_0`$。

LoRA 是 Low-Rank Adaptation 的缩写。它先固定原始权重，再直接学习两个小矩阵 $`A,B`$。基础版本使用整数 $`r\gt{}0`$ 作为中间宽度，令 $`\alpha`$ 为给定的缩放超参数，$`s=\alpha/r`$。

每个输出汇合 r 个方向。常用 $`s=\alpha/r`$ 控制总体更新尺度，固定秩时增大 $`\alpha`$ 会放大分支。它不是保持方差不变的保证。

```math
W_{\rm eff}=W_0+\Delta W,\qquad \Delta W=sBA
```

这里的 $`B`$ 是升维矩阵。为免和批大小混淆，本节把所有要处理的输入行数记作 $`N`$。一条序列中的每个词也可以独占一行。批量和词元两个轴临时合并，计算后再恢复。

| 符号 | 形状 | 用途 |
|---|---|---|
| $`X`$ | $`N\times d_{\rm in}`$ | 每行一个输入 |
| $`W_0`$ | $`d_{\rm out}\times d_{\rm in}`$ | 冻结的基础权重 |
| $`A`$ | $`r\times d_{\rm in}`$ | 提取 $`r`$ 个方向的分量 |
| $`B`$ | $`d_{\rm out}\times r`$ | 把分量组合为输出变化 |
| $`BA`$ | $`d_{\rm out}\times d_{\rm in}`$ | 与基础权重形状相同 |
| $`U=XA^\top`$ | $`N\times r`$ | 低维中间结果 |
| $`Y`$ | $`N\times d_{\rm out}`$ | 基础输出与增量之和 |

### 为什么秩至多为 r？

乘积 $`BA`$ 的第 $`j`$ 行是 $`A`$ 的各行乘以相应系数后相加。即使 $`B`$ 有一万行，所有输出变化仍只能由这 $`r`$ 个方向组合产生。

```math
(BA)_{j,:}=\sum_{k=1}^{r}B_{jk}A_{k,:}
```

```math
\begin{aligned}
{\mathrm{rank}}(sBA)&\le {\mathrm{rank}}(A)\le r,\\[0pt]
{\mathrm{rank}}(sBA)&\le {\mathrm{rank}}(B)\le r.
\end{aligned}
```

同样地，$`BA`$ 的列由 $`B`$ 的列线性组合得到，所以秩也不超过 $`B`$ 的秩。如果 $`B`$ 全零，有效秩暂时是 0。即便各个因子非零，也可能有方向重复。因此 $`r`$ 是上限。原始 $`W_0`$ 和合并后的 $`W_{\rm eff}`$ 都可能满秩，受到限制的是本次任务的更新量。

### 低秩分解和 LoRA 的区别

当手里已经有一个完整矩阵时，可以用奇异值分解（SVD）选取主要方向，保留最大的几个奇异值来构造近似。LoRA 在开始训练时往往还不知道合适的 $`\Delta W`$。它从一开始就把参数写成两个因子，直接根据任务损失调整它们，无需先做全参数微调再分解。如果任务需要的变化超出了这些方向能够表达的范围，效果就会受到限制。

奇异值分解把已有矩阵拆成按强度排序的方向。这里训练开始时还不知道理想更新矩阵，只能从数据直接学两个因子，无需先做分解。

<a name="forward"></a>

## 前向计算与权重合并

[4.1 节](attention.md#qkv)把查询投影写为 $`Q=XW_Q`$。若现在包装的是 `nn.Linear`，里面存储的权重为 $`W_0=W_Q^\top`$。于是 $`XW_0^\top`$ 与 $`XW_Q`$ 完全相同。先把方向统一，再写加法。下式先忽略偏置。

```math
\begin{aligned}
Y&=X(W_0+sBA)^\top\\[0pt]
 &=XW_0^\top+sX(BA)^\top\\[0pt]
 &=XW_0^\top+s(XA^\top)B^\top.
\end{aligned}
```

关键在第三行。$`(BA)^\top=A^\top B^\top`$，转置后顺序颠倒。训练时先用 $`A`$ 把输入压到 $`r`$ 维，再用 $`B`$ 恢复输出宽度。这样可以绕开构造一张完整的增量矩阵。若原层有偏置，每一行只在基础分支加一次。

输入宽 D、输出宽 M 时，$`A^\top`$ 为 D 行 r 列，$`B^\top`$ 为 r 行 M 列。$`XA^\top B^\top`$ 先压到 r 维再展开，等于 $`X(BA)^\top`$，合并权重时存 BA。

### 先走两条分支

取一个三维输入、两个输出，令 $`r=1,\alpha=2`$，于是 $`s=2`$。为观察到变化，这里先给 $`B`$ 设非零值。稍后手算训练的第一步时，会将 $`B`$ 重新置零，保留 $`A`$ 的值。

```math
X=\begin{bmatrix}2&1&1\end{bmatrix},\quad
W_0=\begin{bmatrix}1&0&-1\\0&2&1\end{bmatrix}
```

```math
A=\begin{bmatrix}1&2&-1\end{bmatrix},\qquad
B=\begin{bmatrix}1\\-1\end{bmatrix}
```

先算基础输出。第一项为 $`2-1=1`$，第二项为 $`2+1=3`$。低秩分支只需要提取一个数 $`U=2+2-1=3`$。$`B`$ 让第一个输出增加 3，第二个减少 3，然后同时乘以 2。

```math
XW_0^\top=[1,3],\quad sUB^\top=[6,-6],\quad Y=[7,-3]
```

把同样的两条路放到大一点的线性层里。刚才输入有 3 个数，压成 1 个数，再展开成 2 个数。下图把这三个宽度换成 4096、8、4096。两条路都从同一行输入 $`X`$ 出发，最后相加的是两份长度为 4096 的输出。

只改变中间宽度 $`r`$，观察 $`A`$ 的行数与 $`B`$ 的列数。两者要一起变，这样 $`A`$ 提取的每个数，$`B`$ 都有对应的一列去使用。

<!-- book:widget:branch -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/lora-1.png">
  <img src="../images/figures/lora-1.png" width="100%" alt="图 6.2-1　冻结的线性层与可训练的低秩分支">
</picture>

**图 6.2-1　冻结的线性层与可训练的低秩分支。** 上路保留原来的 4096 维投影，下路先降到 8 维，再升回 4096 维。两路输出形状相同，才能在右侧逐项相加。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#lora/forward)
<!-- /book -->

回到刚才的三维输入。我们已经分别走完两条路，下面把改变量写进一张权重表，验证同一次前向仍得到 $`[7,-3]`$。

### 再合并成一张权重表

```math
\begin{aligned}
W_{\rm eff}&=\begin{bmatrix}1&0&-1\\0&2&1\end{bmatrix}\\[0pt]
&\quad +2\begin{bmatrix}1&2&-1\\-1&-2&1\end{bmatrix}\\[0pt]
&=\begin{bmatrix}3&4&-3\\-2&-2&3\end{bmatrix}.
\end{aligned}
```

用同一行输入 $`X=[2,1,1]`$ 乘上 $`W_{\rm eff}^\top`$。第一项是 $`6+4-3=7`$，第二项是 $`-4-2+3=-3`$。合并后仍是 $`[7,-3]`$。推理时可以把合并后的权重交给普通线性层。如果训练分支有随机失活，应先切到评估模式。有限精度下允许少量舍入误差，量化权重重新量化时还需要单独检查误差。

> 合并后只走一条线性路径。如果把增量写回 $`W_0`$ 后又保留原来的低秩分支，前向就会多算一份更新。网页练习的基础题只返回增量，配套 PyTorch 练习还要验证完整输出。

4.1 把每个输出方向排成一列，这里改成一行。可以给同一组权重分别标出输入轴和输出轴，再检查两种写法的乘积是否相同。

<a name="budget"></a>

## 低秩到底省了多少

不计偏置，原矩阵有 $`d_{\rm in}d_{\rm out}`$ 个元素。新矩阵 $`A`$ 有 $`rd_{\rm in}`$ 个参数，$`B`$ 有 $`rd_{\rm out}`$ 个。想让可训练参数少于全参数微调，需要满足

```math
r(d_{\rm in}+d_{\rm out})\lt{} d_{\rm in}d_{\rm out}
\quad\Longleftrightarrow\quad
r\lt{}\frac{d_{\rm in}d_{\rm out}}{d_{\rm in}+d_{\rm out}}.
```

对等宽的 $`4096\times4096`$ 投影，若 $`r=8`$，基础权重有 16,777,216 个参数，分支有 65,536 个。只比较这一个投影，可训练参数比例为 $`1/256`$，约 0.39%。如果只改查询和值，且两个投影尺寸一样，分支参数数目再乘以 2。

先让计算器只统计一张投影，保持 $`r=8,\alpha=16`$。缩放系数 $`16/8=2`$ 只改变分支乘上的倍数。再切换到手算的 $`3\to2`$，把秩设为 1。原层有 6 个参数，分支需要 $`1\times(3+2)=5`$ 个。若把秩改成 2，分支就需要 10 个，已经比原层多。

<!-- book:widget:budget -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/lora-2.png">
  <img src="../images/figures/lora-2.png" width="100%" alt="图 6.2-2　一层方阵投影的可训练参数量">
</picture>

**图 6.2-2　一层方阵投影的可训练参数量。** 两块窄矩阵合计有 2 × 4096 × 8 = 65,536 个参数，正好是这层原权重的 1/256。比例只针对选中的投影层。缩放系数会改变分支输出，不改变参数量。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#lora/budget)
<!-- /book -->

“可训练参数减少 256 倍”不能推出“总显存也减少 256 倍”。原模型仍要常驻内存，前向仍要生成中间激活，反向可能仍要经过冻结层。通常节省得最直接的是可训练参数的梯度和优化器状态。训练显存还会随序列长度、批量、精度和具体实现变化。

调 $`r`$ 时还要看 $`\alpha`$。如果保持 $`\alpha`$ 不变，增大 $`r`$ 会让 $`s=\alpha/r`$ 变小。想观察中间宽度的影响，可以先固定 $`s`$，让 $`\alpha`$ 随 $`r`$ 成比例变化，并保持数据和训练预算一致。固定 $`s`$ 也无法保证不同秩具有相同的初始化分布和优化轨迹。

<a name="backward"></a>

## 反向传播与首步梯度

给输出接一个标量任务损失 $`\mathcal L`$，记 $`G=\partial\mathcal L/\partial Y`$，形状为 $`N\times d_{\rm out}`$。这一节只讨论任务损失的梯度，不把正则化项混进去。先沿计算图写出两个中间量。

```math
U=XA^\top,\qquad Y=XW_0^\top+sUB^\top
```

### 先求 B 的梯度

固定第 $`n`$ 行输入和第 $`j`$ 个输出。把低秩乘法展开，就能看出每一个 $`B_{jk}`$ 乘的是什么。

```math
Y_{nj}=(XW_0^\top)_{nj}+s\sum_{k=1}^r U_{nk}B_{jk}
```

改变 $`B_{jk}`$ 只会影响第 $`j`$ 个输出，但同一参数被所有输入行共用。局部导数为 $`sU_{nk}`$。对 $`n`$ 求和，把每行的贡献汇总起来。

```math
\frac{\partial\mathcal L}{\partial B_{jk}}
=s\sum_n G_{nj}U_{nk}
\quad\Rightarrow\quad
\nabla_B\mathcal L=sG^\top U
```

维度为 $`(d_{\rm out}\times N)(N\times r)=d_{\rm out}\times r`$，与 $`B`$ 完全相同。这里把输入行数消掉，保留输出编号和低秩方向。

### 再沿 U 回到 A

$`U_{nk}`$ 被所有输出列使用。把这些输出对它的影响相加，得到 $`\partial\mathcal L/\partial U_{nk}=s\sum_jG_{nj}B_{jk}`$。写成矩阵就是 $`sGB`$，形状为 $`N\times r`$。

令 $`H=XA^\top`$。$`B_{jk}`$ 的梯度要跨样本 n 加 $`sG_{nj}H_{nk}`$。把 n 放到相邻内轴，得 $`sG^\top H`$，形状为 M 行 r 列。

再看 $`U_{nk}=\sum_i X_{ni}A_{ki}`$。$`A_{ki}`$ 的局部导数要乘第 $`i`$ 个输入特征。按行汇总得到

```math
\begin{aligned}
\frac{\partial\mathcal L}{\partial A_{ki}}
&=\sum_n \frac{\partial\mathcal L}{\partial U_{nk}}X_{ni},\\[0pt]
\nabla_A\mathcal L&=(sGB)^\top X=sB^\top G^\top X.
\end{aligned}
```

第一项 $`sGB`$ 的形状是 $`N\times r`$。转置以后再乘 $`X`$，结果为 $`r\times d_{\rm in}`$。这正是 $`A`$ 的形状。

### 冻结主干为什么还要对 X 求导？

输入同时参与基础层和低秩分支，两个方向的梯度要相加。基础层的参数可以不更新，输入却可能来自更早的可训练模块。

```math
\boxed{\nabla_X\mathcal L=GW_0+sGBA}
```

如果把 `self.base(x)` 整个包在 `torch.no_grad()` 里，第一项就消失了。冻结层本身的参数可以用 `requires_grad_(False)`。只要输入需要梯度，自动求导仍然能够保留这条路径。

基础分支 $`Y_{nj}=\sum_i X_{ni}W_{0,ji}`$ 给输入贡献 $`GW_0`$。附加分支先回传 $`sGB`$ 再乘 A，两路相加为 $`GW_0+sGBA`$。冻结权重仍需向输入传梯度。

### 为什么先随机初始化 A，再把 B 设成零？

这样 $`BA=0`$，初始前向与原模型一致。上面的公式还告诉我们，$`B=0`$ 会让 $`\nabla_A\mathcal L=0`$，而 $`\nabla_B\mathcal L=sG^\top U`$ 仍可能非零。若两者都从零开始，$`U=0`$，两条任务梯度就同时为零。若数据或梯度恰好抵消，即便 $`A`$ 非零，也不能保证 $`B`$ 一定更新。

<a name="steps"></a>

## 手算两次反传

沿用前面的 $`X=[2,1,1]`$、$`A=[1,2,-1]`$、$`s=2`$ 和基础权重。这次让 $`B_0=[0,0]^\top`$。为单独观察链式法则，取线性标量 $`\mathcal L=Y_{11}+2Y_{12}`$，于是每次反传都有 $`G=[1,2]`$。这个标量只用于验算导数，实际训练中损失随具体任务定义。

第一次前向有 $`U=3`$，$`Y=[1,3]`$。将 $`G`$ 写成一列再乘 $`U`$，得到

```math
\nabla_{B_0}\mathcal L=2\begin{bmatrix}1\\2\end{bmatrix}3
=\begin{bmatrix}6\\12\end{bmatrix},\qquad
\nabla_{A_0}\mathcal L=[0,0,0].
```

用不带动量、没有权重衰减的普通梯度下降，学习率 $`\eta=1/12`$。两块参数同时按照刚才的梯度更新。

```math
B_1=B_0-\eta\nabla_{B_0}\mathcal L=
\begin{bmatrix}-0.5\\-1\end{bmatrix},\qquad A_1=A_0
```

第二次前向的增量为 $`2\times3[-0.5,-1]=[-3,-6]`$，加在原来的 $`[1,3]`$ 上得到 $`[-2,-3]`$。第二次反传时先把梯度送到中间量 $`U`$。

```math
\begin{aligned}
\nabla_U\mathcal L&=2[1,2]\begin{bmatrix}-0.5\\-1\end{bmatrix}=-5,\\[0pt]
\nabla_{A_1}\mathcal L&=-5[2,1,1]\\[0pt]
&=[-10,-5,-5].
\end{aligned}
```

图中第 1 步是前向刚结束，梯度还没算。第 2 步里出现的 0 则是已经算出的梯度。先看 $`B`$ 在第 3 步变成了什么，再解释为什么第 4 步的 $`A`$ 能收到非零梯度。

<!-- book:widget:steps -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/lora-3.png">
  <img src="../images/figures/lora-3.png" width="100%" alt="图 6.2-3　从零增量出发看两次反向传播">
</picture>

**图 6.2-3　从零增量出发看两次反向传播。** 初始时 A 已经算出 3，但 B 全为零。第一次反传中 A 的任务梯度为零，B 收到 6 和 12。按本节的步长更新后，第二次反传中 A 收到 −10、−5、−5。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#lora/steps)
<!-- /book -->

这里容易混淆的是，梯度和优化器更新量是两个不同的量。以上算例中 $`A`$ 第一次更新后保持原值。若使用带解耦权重衰减的 AdamW，参数被纳入这一步且梯度是零张量时，非零参数仍可能因为衰减改变。梯度为 `None` 时，PyTorch 的常用优化器通常跳过这个参数。判断初始化是否正确时，先在 `backward()` 之后、`step()` 之前查看任务梯度。

当 B 初始化为零，A 参与了求导，梯度张量存在但每格为零。冻结且没有旧梯度的基础权重则通常显示 `None`。优化器可能对二者采用不同处理。

<a name="torch"></a>

## 从线性层接回注意力

下面实现基础版 LoRA。先把基础层传进来，保留已有权重和偏置。新增的两个矩阵跟基础层使用同一设备与数值类型。

<!-- book:code:lora -->
<a name="code-lora"></a>

[查看源文件 `lora.py`](../../labs/solutions/lora.py)

```python
"""基础版 LoRA。A、B 均采用 PyTorch 线性层的存储方向。"""
import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("rank 必须是正整数")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        w = base.weight
        self.A = nn.Parameter(w.new_empty(rank, base.in_features))
        self.B = nn.Parameter(w.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        u = F.linear(x, self.A)
        return self.base(x) + self.scale * F.linear(u, self.B)

    def effective_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)
```

**预期输出 · 仅定义，不打印**

输入宽度为 4、输出宽度为 3、秩为 2 时，LoRALinear 的 A 和 B 分别为 [2,4] 和 [3,2]。初始 B 全为 0，effective_weight 返回的权重与原层相同。
<!-- /book -->

1. `nn.Parameter` 让两个矩阵注册到模块中，优化器才能从 `parameters()` 找到它们。`new_empty` 与 `new_zeros` 继承了原权重的设备与数据类型。
2. `kaiming_uniform_` 按输入宽度设置随机初始化范围。这里参考 PEFT 的常用默认设定。原论文采用随机高斯初始化 $`A`$。两种方式都让 $`A`$ 随机、$`B`$ 从零开始。
3. `F.linear(x, self.A)` 对应 $`XA^\top`$。第二次 `F.linear` 得到 $`UB^\top`$。分支都不额外传偏置，基础层已经处理了原来的偏置。
4. `effective_weight()` 计算推理所需的完整权重，不在原权重上累加。原层带偏置时，验证合并需要使用 `F.linear(x, layer.effective_weight(), layer.base.bias)`。

`a=math.sqrt(5)` 在这段初始化中用来得到与普通线性层一致的均匀范围，界为输入宽度平方根的倒数。它不表示前向用了斜率为根号五的激活。

### 只改 Q 与 V 会发生什么？

在 [4.1 自注意力](attention.md#torch) 里，三个投影相互独立。换一套查询参数会改变分数，因而可能改变读哪些词。只更换值投影时，同一层、同一输入下的 $`Q,K`$ 没有变，注意力权重也不会变，读回的内容却可以改变。

回到 [4.1 的两词手算](attention.md#numbers)。第二个查询是 1，两个键是 0 和 $`\ln 3`$，两个值是 $`[2,0]`$ 和 $`[0,4]`$。先固定键和值，只把第二个查询改成 2。指数权重从 $`1:3`$ 变成 $`1:9`$，输出从 $`[0.5,3]`$ 变成 $`[0.2,3.6]`$。

键宽 1，分数为 $`2\cdot0`$ 和 $`2\ln3=\ln9`$。权重变成 0.1、0.9，所以第一列输出 $`2\times0.1`$，第二列 $`4\times0.9`$。

复位后只改第二个值，把它换成 $`[2,4]`$。这时两行的第一个坐标都是 2，不论怎样加权都得到 2。第二个坐标仍是 $`0.75\times4=3`$。

<!-- book:widget:transfer -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/lora-4.png">
  <img src="../images/figures/lora-4.png" width="100%" alt="图 6.2-4　在两词自注意力算例上加入低秩更新">
</picture>

**图 6.2-4　在两词自注意力算例上加入低秩更新。** 未改动投影时，第二个词的权重是 (0.25, 0.75)，输出是 (0.50, 3.00)。只改值投影会改变加权平均中的向量，注意力权重保持不变。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#lora/torch)
<!-- /book -->

第 4.1 节的单头注意力模块可原样复用。用 `deepcopy` 先保留原模块用于对照，再冻结副本中的原参数。只包装 `q` 与 `v`，没有包装的 `k` 也应被冻结。下面的函数接受 `LoRALinear` 这个类作为 `adapter_type`。

<!-- book:code:connect -->
<a name="code-connect"></a>

[查看源文件 `connect.py`](../../labs/solutions/connect.py)

```python
"""冻结一个注意力头，在副本的 Q、V 上安装 LoRA。"""
from copy import deepcopy

import torch


def adapt(attention, adapter_type, rank, alpha):
    new = deepcopy(attention).requires_grad_(False)
    new.q = adapter_type(new.q, rank, alpha)
    new.v = adapter_type(new.v, rank, alpha)
    return new


@torch.no_grad()
def merged_copy(adapted):
    new = deepcopy(adapted)
    for name in ("q", "v"):
        branch = getattr(new, name)
        layer = branch.base
        layer.weight.copy_(branch.effective_weight())
        setattr(new, name, layer)
    return new.eval()
```

**预期输出 · 仅定义，不打印**

adapt 返回一个注意力头副本，只有 Q 和 V 的 LoRA 参数可训练。merged_copy 将两处分支合入普通线性层，返回用于评估的副本。
<!-- /book -->

在复制出的推理模块中，`copy_` 将合并后的数值写入基础层，再用该层替换适配器。这样返回的对象只有普通线性层。两个副本相互独立，多次从同一个训练模块导出都不会重复累加。

本例选 $`d_{\rm in}=5,d_k=3,d_v=2,r=2`$，查询分支有 $`2(5+3)=16`$ 个参数，值分支有 $`2(5+2)=14`$ 个。合计 30 个，甚至多于这两个微型基础投影原有的 25 个参数。它用来检验非方阵和程序连接。实际选择哪些投影、是否覆盖前馈层，需要结合训练预算和验证结果判断。

`@torch.no_grad()` 让合并时的 `copy_` 不进入求导记录。把增量复制到新权重后只走一次线性层，若再经过原适配分支就重复加了更新。

<a name="practice"></a>

## 排查与手写练习

| 观察到的现象 | 第一个检查点 | 验证办法 |
|---|---|---|
| 装完分支，初始输出就变了 | $`B`$ 是否为零，偏置是否多加 | 固定输入，比较基础层与新层 |
| 两个矩阵从第一步起一直没有梯度信号 | 两者是否都初始化成了零 | 打印 $`U`$、$`G`$ 和 $`G^\top U`$ |
| 第一轮 $`A`$ 的任务梯度是零 | 默认零增量初始化 | 在非零 $`B`$ 更新后重新前向并清空旧梯度 |
| 秩改成 2 以后输出差一倍 | 是否按 $`\alpha/r`$ 缩放 | 用 $`r=2,\alpha=6`$ 的非方阵核对两条路径 |
| 合并后输出异常 | 分支是否还在，是否再次加了增量 | 比较两次独立导出的结果与原双分支输出 |

`zip(*rows)` 把多行展开为参数，每次各取同一列。算首步梯度时先检查 B 的方向，再用更新后的 B 判断第二次反传的符号。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 一个 3 输入、2 输出的权重矩阵取秩 2，分支有几个可训练参数？**

- A. 6
- B. 5
- C. 10

<details>
<summary>核对答案与理由</summary>

**C**　降维因子有 2 × 3 个，升维因子有 2 × 2 个。这个微型例子中的 10 个参数多于原矩阵的 6 个。

</details>

**2. A 随机，B 全零。只看任务损失，第一次反传时哪个结论一定成立？**

- A. A 的梯度为零
- B. B 的梯度一定非零
- C. A 经过优化器后一定不变

<details>
<summary>核对答案与理由</summary>

**A**　A 的梯度含有 B 这个因子。B 的梯度还要看输入与上游信号。优化器也可能执行权重衰减。

</details>

**3. 同一输入、同一注意力层，关闭随机性，只给 V 加 LoRA。哪个量一定不变？**

- A. 加权输出
- B. 注意力权重
- C. 值向量

<details>
<summary>核对答案与理由</summary>

**B**　权重只依赖查询、键和掩码。V 的变化可改变本层输出，也可能间接影响后续层。

</details>
<!-- /book -->

在网页上先完成一个低秩分支，随后尝试第二题“合并权重”。再用 `labs/unit/lora.py` 完成整个类，最后在 `labs/mini_projects/connect.py` 把它接回自己的注意力头。请先独立写一次，再根据失败的检查回到对应推导。

先遮住第二次反传的答案，写出第二次反传中 `A1` 梯度的正负号。再运行 `python -m labs.gradients lora`，按行对照两次反传和[中心差分](../guide/setup.md#gradients)。注意两次测量之间只改了 B。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-lora"></a>

#### 计算低秩增量

给定一个输入向量、两个低秩因子和缩放超参数，先降维、再升维。只返回低秩分支给每个输出增加的量。

- x　长度为输入宽度的一维列表。
- A　每行对应一个低秩方向，行数即 r。
- B　每行对应一个输出，列数为 r。
- alpha　标量，最后要按 alpha / r 缩放。

一维列表，长度和 B 的行数相同。不要加基础层输出。

```python
def solve(x, A, B, alpha):
    # 先算低维表示，再组合回输出宽度
    r = len(A)
    return []
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#lora/ide/lora)

**沿用手算**

输入　`[[2,1,1],[[1,2,-1]],[[1],[-1]],2]`

输出　`[6,-6]`

输出是增量。低维数是 3，缩放系数为 2。

<details>
<summary>逐步提示</summary>

1. 先计算 A 每一行和 x 的内积，得到长度为 r 的向量。
2. 同一个矩阵向量乘法可以用两次。第二次用 B，每行结果乘 alpha / len(A)。

</details>

<details>
<summary>查看本题 5 组测试</summary>

**沿用手算**

```json
{"input":[[2,1,1],[[1,2,-1]],[[1],[-1]],2],"expected":[6,-6]}
```

输出是增量。低维数是 3，缩放系数为 2。

**三个输出**

```json
{"input":[[2,1,1],[[1,2,-1]],[[1],[-1],[2]],1],"expected":[3,-3,6]}
```

B 有 3 行，结果也应该有 3 项。

**秩为二**

```json
{"input":[[2,3],[[1,0],[0,1]],[[1,2],[0,-2]],4],"expected":[16,-12]}
```

秩为 2，缩放系数是 4/2。

**初始零增量**

```json
{"input":[[1,2],[[1,1]],[[0],[0]],8],"expected":[0,0]}
```

B 从零开始，整个分支输出为零。

**非方阵与分数**

```json
{"input":[[2,-1,1],[[1,0,1],[0,1,0]],[[1,-2],[0,3],[2,2]],1],"expected":[2.5,-1.5,2]}
```

低维表示为 [3, -1]，最后乘 0.5。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, A, B, alpha):
    def matvec(matrix, vector):
        return [sum(a*b for a,b in zip(row, vector))
                for row in matrix]
    u = matvec(A, x)
    return [alpha * y / len(A) for y in matvec(B, u)]
```

</details>

<a name="exercise-merge"></a>

#### 合并推理权重

给出冻结权重 W 和两个低秩因子，返回可以直接交给普通线性层的合并权重。保持输出单元在行，不要改写传入的 W。

- W　输出宽度行、输入宽度列。
- A、B　形状为 [r, 输入宽度] 和 [输出宽度, r]。
- alpha　缩放超参数。

返回二维列表 W + (alpha / r) BA，形状与 W 相同。这里只合并权重，不加偏置。

```python
def solve(W, A, B, alpha):
    r = len(A)
    # 别把增量加到 W 两次
    return []
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#lora/ide/merge)

**两行三列**

输入　`[[[1,0,-1],[0,2,1]],[[1,2,-1]],[[1],[-1]],2]`

输出　`[[3,4,-3],[-2,-2,3]]`

核对合并后的第一行是否为 [3, 4, -3]。

<details>
<summary>逐步提示</summary>

1. BA 的第 i 行第 j 列，是 B 的第 i 行和 A 的第 j 列的内积。
2. 为每个元素新建结果，再加上 W 的同一元素。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**两行三列**

```json
{"input":[[[1,0,-1],[0,2,1]],[[1,2,-1]],[[1],[-1]],2],"expected":[[3,4,-3],[-2,-2,3]]}
```

核对合并后的第一行是否为 [3, 4, -3]。

**多方向**

```json
{"input":[[[1,2],[3,4]],[[1,-1],[0,2]],[[1,2],[2,-1]],3],"expected":[[2.5,6.5],[6,-2]]}
```

先算 BA，得到 [[1,3],[2,-4]]，缩放 1.5 倍。

**零分支**

```json
{"input":[[[0,1]],[[2,3]],[[0]],4],"expected":[[0,1]]}
```

B 为零，合并结果必须等于 W。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(W, A, B, alpha):
    cols = list(zip(*A))
    s = alpha / len(A)
    return [[w + s * sum(c*d for c,d in zip(b, col))
             for w, col in zip(row, cols)]
            for row, b in zip(W, B)]
```

</details>

**完整手写任务**　补全 [labs/unit/lora.py](../../labs/unit/lora.py)，从 仓库或练习包根目录运行 `python -m labs.check lora`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

> 判断一个适配器是否装对，可以分三次检查。刚装好时输出相同，反向时只有目标参数收到应有的梯度，合并后普通线性层能复现训练分支的推理输出。

<a name="sources"></a>

## 参考与阅读建议

- [Hu 等，LoRA，§4 与 §7](https://arxiv.org/pdf/2106.09685#page=4) 介绍了对更新量进行低秩参数化、缩放、初始化和投影层选择。秩的分解示例与两次梯度验算为本节自拟。
- [Microsoft LoRA，Linear 的实现](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py) 用于对照两次投影、缩放和合并方向。本节改用单独的推理副本，避免切换模式时就地改变训练权重。
- [Hugging Face PEFT，LoRA 初始化和目标模块](https://huggingface.co/docs/peft/en/developer_guides/lora) 用于区分常用默认初始化、原论文设置和其他初始化选项。本节只讨论基础缩放，其他变体要重新核对缩放规则。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 分别用于核对权重的存储方向、任务梯度与解耦衰减的区别。

<!-- book:footer -->
---

← 上一节 [6.1 SFT 与多轮标签](sft.md)　·　[全书目录](../../README.md#contents)　·　下一节 [6.3 混合精度训练](amp.md) →
<!-- /book -->

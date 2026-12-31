# LoRA 低秩适配

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#lora) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#lora/ide) · [手写接口](../../labs/unit/lora.py) · [参考实现](../../labs/solutions/lora.py) <!-- handbook-navigation -->

4.1 节的注意力头已经会读上下文。如果想让它学会新的匹配方式，需要改动投影矩阵中的每个参数吗？我们从矩阵的秩开始，给原来的线性层加一条可以单独训练的分支。

<!-- widget:branch -->

## 先弄清矩阵的秩 {#rank}

想象一条把 3 个输入特征变成 2 个输出特征的线性层。微调前后，第一条输出规则需要增加“第一个特征，加两倍第二个特征，再减第三个特征”。第二条输出规则刚好需要减掉同一个量。要保存这种变化，两条完整的规则就有了重复。

把这两条变化写成矩阵的两行。为了看得清楚，先沿用 PyTorch 的权重存储方向，**每行对应一个输出单元**。输入仍按行排放。

$$
\Delta W=
\begin{bmatrix}
1&2&-1\\
-1&-2&1
\end{bmatrix}
$$

### 有几条互相独立的方向？

第二行等于第一行乘 $-1$，所以只需要保存第一行和两个组合系数。一般地，如果一组行向量中没有任何一行能由其他行线性组合得到，就称它们线性无关。一个矩阵最多能取出多少条线性无关的行，这个数就是它的**秩**。用列来数也会得到相同的结果。

上面的矩阵有两个非零行，但秩为 1。全零矩阵的秩为 0。对于 $m\times n$ 矩阵，秩最多是 $\min(m,n)$。矩阵里有多少个非零元素，并不能直接告诉你秩有多大。

### 从秩 1 到秩 2

换一个例子。把 $[1,0,1]$ 和 $[0,1,1]$ 当作两个基础方向。它们互不成比例，彼此独立。第三行 $[1,1,2]$ 正好是前两行相加。

$$
\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
=
\underbrace{\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}}_{\text{组合系数 }B}
\underbrace{\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}}_{\text{基础方向 }A}
$$

第三行没有引入独立方向，所以矩阵的秩为 2。右边有 12 个数，反而多于左边的 9 个数。这个例子用来解释分解存在的原因。究竟能否节省参数，稍后要单独算账。

## 分解的是哪一个矩阵 {#factor}

把预训练线性层的权重记作 $W_0$，设输入宽度为 $d_{\rm in}$，输出宽度为 $d_{\rm out}$。如果进行全参数微调，训练结束后权重变成 $W'$，两者相差 $\Delta W=W'-W_0$。

LoRA 是 Low-Rank Adaptation 的缩写。它先固定原始权重，再直接学习两个小矩阵 $A,B$。基础版本使用整数 $r>0$ 作为中间宽度，令 $\alpha$ 为给定的缩放超参数，$s=\alpha/r$。

$$
W_{\rm eff}=W_0+\Delta W,\qquad \Delta W=sBA
$$

这里的 $B$ 是升维矩阵。为免和批大小混淆，本节把所有要处理的输入行数记作 $N$。一条序列中的每个词也可以独占一行。批量和词元两个轴临时合并，计算后再恢复。

| 符号 | 形状 | 用途 |
|---|---|---|
| $X$ | $N\times d_{\rm in}$ | 每行一个输入 |
| $W_0$ | $d_{\rm out}\times d_{\rm in}$ | 冻结的基础权重 |
| $A$ | $r\times d_{\rm in}$ | 提取 $r$ 个方向的分量 |
| $B$ | $d_{\rm out}\times r$ | 把分量组合为输出变化 |
| $BA$ | $d_{\rm out}\times d_{\rm in}$ | 与基础权重形状相同 |
| $U=XA^\top$ | $N\times r$ | 低维中间结果 |
| $Y$ | $N\times d_{\rm out}$ | 基础输出与增量之和 |

### 为什么秩至多为 r？

乘积 $BA$ 的第 $j$ 行是 $A$ 的各行乘以相应系数后相加。即使 $B$ 有一万行，所有输出变化仍只能由这 $r$ 个方向组合产生。

$$
(BA)_{j,:}=\sum_{k=1}^{r}B_{jk}A_{k,:}
$$

$$
\begin{aligned}
\operatorname{rank}(sBA)&\le \operatorname{rank}(A)\le r,\\
\operatorname{rank}(sBA)&\le \operatorname{rank}(B)\le r.
\end{aligned}
$$

同样地，$BA$ 的列由 $B$ 的列线性组合得到，所以秩也不超过 $B$ 的秩。如果 $B$ 全零，有效秩暂时是 0。即便各个因子非零，也可能有方向重复。因此 $r$ 是上限。原始 $W_0$ 和合并后的 $W_{\rm eff}$ 都可能满秩，受到限制的是本次任务的更新量。

### 低秩分解和 LoRA 的区别

当手里已经有一个完整矩阵时，可以用奇异值分解（SVD）选取主要方向，保留最大的几个奇异值来构造近似。LoRA 在开始训练时往往还不知道合适的 $\Delta W$。它从一开始就把参数写成两个因子，直接根据任务损失调整它们，无需先做全参数微调再分解。如果任务需要的变化超出了这些方向能够表达的范围，效果就会受到限制。

## 前向计算与权重合并 {#forward}

上一节把查询投影写为 $Q=XW_Q$。若现在包装的是 `nn.Linear`，里面存储的权重为 $W_0=W_Q^\top$。于是 $XW_0^\top$ 与 $XW_Q$ 完全相同。先把方向统一，再写加法。下式先忽略偏置。

$$
\begin{aligned}
Y&=X(W_0+sBA)^\top\\
 &=XW_0^\top+sX(BA)^\top\\
 &=XW_0^\top+s(XA^\top)B^\top.
\end{aligned}
$$

关键在第三行。$(BA)^\top=A^\top B^\top$，转置后顺序颠倒。训练时先用 $A$ 把输入压到 $r$ 维，再用 $B$ 恢复输出宽度。这样可以绕开构造一张完整的增量矩阵。若原层有偏置，每一行只在基础分支加一次。

### 先走两条分支

取一个三维输入、两个输出，令 $r=1,\alpha=2$，于是 $s=2$。为观察到变化，这里先给 $B$ 设非零值。下一节讲训练时会重新从零开始。

$$
X=\begin{bmatrix}2&1&1\end{bmatrix},\quad
W_0=\begin{bmatrix}1&0&-1\\0&2&1\end{bmatrix}
$$

$$
A=\begin{bmatrix}1&2&-1\end{bmatrix},\qquad
B=\begin{bmatrix}1\\-1\end{bmatrix}
$$

先算基础输出。第一项为 $2-1=1$，第二项为 $2+1=3$。低秩分支只需要提取一个数 $U=2+2-1=3$。$B$ 让第一个输出增加 3，第二个减少 3，然后同时乘以 2。

$$
XW_0^\top=[1,3],\quad sUB^\top=[6,-6],\quad Y=[7,-3]
$$

### 再合并成一张权重表

$$
\begin{aligned}
W_{\rm eff}&=\begin{bmatrix}1&0&-1\\0&2&1\end{bmatrix}\\
&\quad +2\begin{bmatrix}1&2&-1\\-1&-2&1\end{bmatrix}\\
&=\begin{bmatrix}3&4&-3\\-2&-2&3\end{bmatrix}.
\end{aligned}
$$

直接计算 $XW_{\rm eff}^\top=[6+4-3,-4-2+3]=[7,-3]$，结果一致。推理时可以把合并后的权重交给普通线性层。如果训练分支有随机失活，应先切到评估模式。有限精度下允许少量舍入误差，量化权重重新量化时还需要单独检查误差。

> 合并后只走一条线性路径。如果把增量写回 $W_0$ 后又保留原来的低秩分支，前向就会多算一份更新。网页练习的基础题只返回增量，配套 PyTorch 练习还要验证完整输出。

## 低秩到底省了多少 {#budget}

不计偏置，原矩阵有 $d_{\rm in}d_{\rm out}$ 个元素。新矩阵 $A$ 有 $rd_{\rm in}$ 个参数，$B$ 有 $rd_{\rm out}$ 个。想让可训练参数少于全参数微调，需要满足

$$
r(d_{\rm in}+d_{\rm out})< d_{\rm in}d_{\rm out}
\quad\Longleftrightarrow\quad
r<\frac{d_{\rm in}d_{\rm out}}{d_{\rm in}+d_{\rm out}}.
$$

对等宽的 $4096\times4096$ 投影，若 $r=8$，基础权重有 16,777,216 个参数，分支有 65,536 个。只比较这一个投影，可训练参数比例为 $1/256$，约 0.39%。如果只改查询和值，且两个投影尺寸一样，分支参数数目再乘以 2。

<!-- widget:budget -->

“可训练参数减少 256 倍”不能推出“总显存也减少 256 倍”。原模型仍要常驻内存，前向仍要生成中间激活，反向可能仍要经过冻结层。通常节省得最直接的是可训练参数的梯度和优化器状态。训练显存还会随序列长度、批量、精度和具体实现变化。

调 $r$ 时还要看 $\alpha$。如果保持 $\alpha$ 不变，增大 $r$ 会让 $s=\alpha/r$ 变小。想观察中间宽度的影响，可以先固定 $s$，让 $\alpha$ 随 $r$ 成比例变化，并保持数据和训练预算一致。固定 $s$ 也无法保证不同秩具有相同的初始化分布和优化轨迹。

## 反向传播与首步梯度 {#backward}

给输出接一个标量任务损失 $\mathcal L$，记 $G=\partial\mathcal L/\partial Y$，形状为 $N\times d_{\rm out}$。这一节只讨论任务损失的梯度，不把正则化项混进去。先沿计算图写出两个中间量。

$$
U=XA^\top,\qquad Y=XW_0^\top+sUB^\top
$$

### 先求 B 的梯度

固定第 $n$ 行输入和第 $j$ 个输出。把低秩乘法展开，就能看出每一个 $B_{jk}$ 乘的是什么。

$$
Y_{nj}=(XW_0^\top)_{nj}+s\sum_{k=1}^r U_{nk}B_{jk}
$$

改变 $B_{jk}$ 只会影响第 $j$ 个输出，但同一参数被所有输入行共用。局部导数为 $sU_{nk}$。对 $n$ 求和，把每行的贡献汇总起来。

$$
\frac{\partial\mathcal L}{\partial B_{jk}}
=s\sum_n G_{nj}U_{nk}
\quad\Rightarrow\quad
\nabla_B\mathcal L=sG^\top U
$$

维度为 $(d_{\rm out}\times N)(N\times r)=d_{\rm out}\times r$，与 $B$ 完全相同。这里把输入行数消掉，保留输出编号和低秩方向。

### 再沿 U 回到 A

$U_{nk}$ 被所有输出列使用。把这些输出对它的影响相加，得到 $\partial\mathcal L/\partial U_{nk}=s\sum_jG_{nj}B_{jk}$。写成矩阵就是 $sGB$，形状为 $N\times r$。

再看 $U_{nk}=\sum_i X_{ni}A_{ki}$。$A_{ki}$ 的局部导数要乘第 $i$ 个输入特征。按行汇总得到

$$
\begin{aligned}
\frac{\partial\mathcal L}{\partial A_{ki}}
&=\sum_n \frac{\partial\mathcal L}{\partial U_{nk}}X_{ni},\\
\nabla_A\mathcal L&=(sGB)^\top X=sB^\top G^\top X.
\end{aligned}
$$

第一项 $sGB$ 的形状是 $N\times r$。转置以后再乘 $X$，结果为 $r\times d_{\rm in}$。这正是 $A$ 的形状。

### 冻结主干为什么还要对 X 求导？

输入同时参与基础层和低秩分支，两个方向的梯度要相加。基础层的参数可以不更新，输入却可能来自更早的可训练模块。

$$
\boxed{\nabla_X\mathcal L=GW_0+sGBA}
$$

如果把 `self.base(x)` 整个包在 `torch.no_grad()` 里，第一项就消失了。冻结层本身的参数可以用 `requires_grad_(False)`。只要输入需要梯度，自动求导仍然能够保留这条路径。

### 为什么先随机初始化 A，再把 B 设成零？

这样 $BA=0$，初始前向与原模型一致。上面的公式还告诉我们，$B=0$ 会让 $\nabla_A\mathcal L=0$，而 $\nabla_B\mathcal L=sG^\top U$ 仍可能非零。若两者都从零开始，$U=0$，两条任务梯度就同时为零。若数据或梯度恰好抵消，即便 $A$ 非零，也不能保证 $B$ 一定更新。

## 手算两次反传 {#steps}

沿用前面的 $X=[2,1,1]$、$A=[1,2,-1]$、$s=2$ 和基础权重。这次让 $B_0=[0,0]^\top$。为单独观察链式法则，取线性标量 $\mathcal L=Y_{11}+2Y_{12}$，于是每次反传都有 $G=[1,2]$。这个标量只用于验算导数，实际训练中损失随具体任务定义。

第一次前向有 $U=3$，$Y=[1,3]$。将 $G$ 写成一列再乘 $U$，得到

$$
\nabla_{B_0}\mathcal L=2\begin{bmatrix}1\\2\end{bmatrix}3
=\begin{bmatrix}6\\12\end{bmatrix},\qquad
\nabla_{A_0}\mathcal L=[0,0,0].
$$

用不带动量、没有权重衰减的普通梯度下降，学习率 $\eta=1/12$。两块参数同时按照刚才的梯度更新。

$$
B_1=B_0-\eta\nabla_{B_0}\mathcal L=
\begin{bmatrix}-0.5\\-1\end{bmatrix},\qquad A_1=A_0
$$

第二次前向的增量为 $2\times3[-0.5,-1]=[-3,-6]$，加在原来的 $[1,3]$ 上得到 $[-2,-3]$。第二次反传时先把梯度送到中间量 $U$。

$$
\begin{aligned}
\nabla_U\mathcal L&=2[1,2]\begin{bmatrix}-0.5\\-1\end{bmatrix}=-5,\\
\nabla_{A_1}\mathcal L&=-5[2,1,1]\\
&=[-10,-5,-5].
\end{aligned}
$$

<!-- widget:steps -->

这里容易混淆的是，梯度和优化器更新量是两个不同的量。以上算例中 $A$ 第一次更新后保持原值。若使用带解耦权重衰减的 AdamW，参数被纳入这一步且梯度是零张量时，非零参数仍可能因为衰减改变。梯度为 `None` 时，PyTorch 的常用优化器通常跳过这个参数。判断初始化是否正确时，先在 `backward()` 之后、`step()` 之前查看任务梯度。

## 从线性层接回注意力 {#torch}

下面实现基础版 LoRA。先把基础层传进来，保留已有权重和偏置。新增的两个矩阵跟基础层使用同一设备与数值类型。

<!-- code:lora -->

1. `nn.Parameter` 让两个矩阵注册到模块中，优化器才能从 `parameters()` 找到它们。`new_empty` 与 `new_zeros` 继承了原权重的设备与数据类型。
2. `kaiming_uniform_` 按输入宽度设置随机初始化范围。这里参考 PEFT 的常用默认设定。原论文采用随机高斯初始化 $A$。两种方式都让 $A$ 随机、$B$ 从零开始。
3. `F.linear(x, self.A)` 对应 $XA^\top$。第二次 `F.linear` 得到 $UB^\top$。分支都不额外传偏置，基础层已经处理了原来的偏置。
4. `effective_weight()` 计算推理所需的完整权重，不在原权重上累加。原层带偏置时，验证合并需要使用 `F.linear(x, layer.effective_weight(), layer.base.bias)`。

### 只改 Q 与 V 会发生什么？

在 [4.1 自注意力](https://iur33.github.io/dl-posttraining-handbook/#attention/torch) 里，三个投影相互独立。换一套查询参数会改变分数，因而可能改变读哪些词。只更换值投影时，同一层、同一输入下的 $Q,K$ 没有变，注意力权重也不会变，读回的内容却可以改变。

<!-- widget:transfer -->

第一节的模块可原样复用。用 `deepcopy` 先保留原模块用于对照，再冻结副本中的原参数。只包装 `q` 与 `v`，没有包装的 `k` 也应被冻结。下面的函数接受 `LoRALinear` 这个类作为 `adapter_type`。

<!-- code:connect -->

在复制出的推理模块中，`copy_` 将合并后的数值写入基础层，再用该层替换适配器。这样返回的对象只有普通线性层。两个副本相互独立，多次从同一个训练模块导出都不会重复累加。

本例选 $d_{\rm in}=5,d_k=3,d_v=2,r=2$，查询分支有 $2(5+3)=16$ 个参数，值分支有 $2(5+2)=14$ 个。合计 30 个，甚至多于这两个微型基础投影原有的 25 个参数。它用来检验非方阵和程序连接。实际选择哪些投影、是否覆盖前馈层，需要结合训练预算和验证结果判断。

## 排查与手写练习 {#practice}

| 观察到的现象 | 第一个检查点 | 验证办法 |
|---|---|---|
| 装完分支，初始输出就变了 | $B$ 是否为零，偏置是否多加 | 固定输入，比较基础层与新层 |
| 两个矩阵从第一步起一直没有梯度信号 | 两者是否都初始化成了零 | 打印 $U$、$G$ 和 $G^\top U$ |
| 第一轮 $A$ 的任务梯度是零 | 默认零增量初始化 | 在非零 $B$ 更新后重新前向并清空旧梯度 |
| 秩改成 2 以后输出差一倍 | 是否按 $\alpha/r$ 缩放 | 用 $r=2,\alpha=6$ 的非方阵核对两条路径 |
| 合并后输出异常 | 分支是否还在，是否再次加了增量 | 比较两次独立导出的结果与原双分支输出 |

<!-- widget:questions -->

在网页上先完成一个低秩分支，随后尝试第二题“合并权重”。再用 `labs/unit/lora.py` 完成整个类，最后在 `labs/mini_projects/connect.py` 把它接回自己的注意力头。请先独立写一次，再根据失败的检查回到对应推导。

先遮住第二次反传的答案，写出 `A1` 的符号。再运行 `python -m labs.gradients lora`，按行对照两次反传和[中心差分](https://iur33.github.io/dl-posttraining-handbook/#setup/gradients)。注意两次测量之间只改了 B。

<!-- widget:actions -->

> 判断一个适配器是否装对，可以分三次检查。刚装好时输出相同，反向时只有目标参数收到应有的梯度，合并后普通线性层能复现训练分支的推理输出。

## 参考与阅读建议 {#sources}

- [Hu 等，LoRA，§4 与 §7](https://arxiv.org/pdf/2106.09685#page=4) 介绍了对更新量进行低秩参数化、缩放、初始化和投影层选择。秩的分解示例与两次梯度验算为本节自拟。
- [Microsoft LoRA，Linear 的实现](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py) 用于对照两次投影、缩放和合并方向。本节改用单独的推理副本，避免切换模式时就地改变训练权重。
- [Hugging Face PEFT，LoRA 初始化和目标模块](https://huggingface.co/docs/peft/en/developer_guides/lora) 用于区分常用默认初始化、原论文设置和其他初始化选项。本节只讨论基础缩放，其他变体要重新核对缩放规则。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 分别用于核对权重的存储方向、任务梯度与解耦衰减的区别。

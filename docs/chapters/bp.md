# 反向传播与计算图

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#bp) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#bp/ide) · [手写接口](../../labs/unit/bp.py) · [参考实现](../../labs/solutions/bp.py) <!-- handbook-navigation -->

一个输入同时影响两个隐藏单元。损失传回来时，你要把两条路的梯度相加，还是相乘？先在图中算一遍 $x=2$，再切到反向。你会看到一条路希望把输入减小，另一条路希望把它增大。

<!-- widget:graph -->

## 第一遍只追踪一个数 {#fork}

把两条支路中激活之前的数叫 $u$，激活后的数叫 $h$。这里使用 ReLU。输出是两个隐藏值的加权和，目标是 6，损失取平方差的一半。

$$
u_1=x,\quad u_2=3-x,\qquad
h_i=\max(0,u_i),
$$
$$
\hat y=2h_1+3h_2,\qquad
L=\frac12(\hat y-6)^2.
$$

设 $x=2$。那么 $u_1=2$、$u_2=1$，两个神经元都通过，$\hat y=2\times2+3\times1=7$，$L=0.5$。前向时先存下 $u_1,u_2$，稍后要判断哪条路能传回梯度。

从末尾开始，$\partial L/\partial \hat y=7-6=1$。给第一项 $h_1$ 加一点点，输出以 2 倍的速度变化，损失对 $h_1$ 的导数就是 $1\times2=2$。另一项得到 3。两个 ReLU 目前局部斜率都是 1，继续向前。

| 路径 | 损失到输出 | 输出到隐藏值 | ReLU 斜率 | 隐藏层输入对 $x$ 的导数 | 贡献 |
|---|---:|---:|---:|---:|---:|
| 经第一支 | 1 | 2 | 1 | 1 | 2 |
| 经第二支 | 1 | 3 | 1 | $-1$ | $-3$ |

两条路径对同一个 $x$ 的影响同时发生。把贡献加起来得到 $\partial L/\partial x=2-3=-1$。把 $x$ 增到 2.01，预测变成 $6.99$，损失变成 $0.49005$。差值约为 $-0.01$，斜率与刚才一致。若把图里的输入换成 4，第二个 ReLU 关闭，第二条路尽管有输出权重 3，也给输入贡献 0。

> **沿一条路径连乘，在分叉返回同一个量时相加。** 反向传播会保存并复用已经汇总好的导数，这样同一段下游路径只需计算一次。

## 为什么引入传播误差 δ {#delta}

多层网络里，第 $\ell$ 层所有权重共享同一批上游导数。为了给一层中的每条连线求导，先给每个神经元算一个公共量。单个样本采用列向量，先明确下标方向。令第 $\ell$ 层输入宽度为 $d_{\ell-1}$，输出宽度为 $d_\ell$，$A^\ell$ 的**行号是接收者，列号是来源**。

$$
a_j^\ell=b_j^\ell+\sum_{i=1}^{d_{\ell-1}}A_{ji}^\ell h_i^{\ell-1},
\qquad
h_j^\ell=\phi_\ell(a_j^\ell).
$$

定义 $\delta_j^\ell=\partial L/\partial a_j^\ell$。有些讲义用 $z$ 表示激活后的值，本节统一用 $h$，而 $a$ 表示进激活函数之前的加权和。由于 $A_{ji}^\ell$ 只直接影响本层的第 $j$ 个加权和，

$$
\frac{\partial L}{\partial A_{ji}^\ell}
=\frac{\partial L}{\partial a_j^\ell}
\frac{\partial a_j^\ell}{\partial A_{ji}^\ell}
=\delta_j^\ell h_i^{\ell-1},\qquad
\frac{\partial L}{\partial b_j^\ell}=\delta_j^\ell.
$$

于是同一个神经元的所有入边都复用一个 $\delta_j^\ell$。输入是 0 的那条连线即使接收到很大的 $\delta$，本样本给它的权重梯度也仍为 0。偏置相当于始终收到输入 1。

## 输出层何时可以直接做减法 {#output}

先按单样本、无权重、单位温度推导。对回归，假设固定方差高斯噪声可导出平方损失。对二分类，给定输入后的标签服从伯努利分布。对单选多分类，标签服从类别分布。它们的似然与损失关系见 [1.2](https://iur33.github.io/dl-posttraining-handbook/#prob) 和 [1.3](https://iur33.github.io/dl-posttraining-handbook/#softmax)。

| 最后一层 | 单样本损失 | 对加权和的导数 |
|---|---|---|
| 恒等映射 $\hat y=a$ | $\tfrac12(a-y)^2$ | $a-y$ |
| $\hat y=\sigma(a)$ | 二元交叉熵 | $\hat y-y$ |
| $\hat y=\operatorname{softmax}(a)$ | 多分类交叉熵 | $\hat y-y$ |

第一行对平方求导消去一半。第二行用链式法则先得到对概率的导数，再乘 Sigmoid 导数。

$$
\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)
=-y(1-p)+(1-y)p=p-y.
$$

第三行要用 Softmax 的所有偏导，不能把每类独立当成 Sigmoid。若改用 Sigmoid 接半平方损失，$\delta=(p-y)p(1-p)$。取 $p=0.8,y=1$，结果从 $-0.2$ 变为 $-0.032$。这就是为什么不能把“预测减真实”当作 $\delta$ 的定义。若框架对 $N$ 个样本、$K$ 个回归维度做普通均方，梯度还会多出 $2/(NK)$ 的系数。

## 隐藏层的下标从哪里来 {#hidden}

第 $\ell$ 层的 $h_j^\ell$ 进入下一层的每一个神经元。下一层第 $k$ 个加权和里有一项 $A_{kj}^{\ell+1}h_j^\ell$，其他项对 $h_j^\ell$ 求导全部消失。先汇总所有下一层误差，再穿过本层的激活。

$$
\frac{\partial L}{\partial h_j^\ell}
=\sum_{k=1}^{d_{\ell+1}}
\delta_k^{\ell+1} A_{kj}^{\ell+1},
$$
$$
\boxed{
\delta_j^\ell=\phi_\ell'(a_j^\ell)
\sum_{k=1}^{d_{\ell+1}} A_{kj}^{\ell+1}\delta_k^{\ell+1}
}.
$$

用图中的第一层验证一次。输出层只有一个加权和，$\delta^{\rm out}=1$，连接权重分别为 2 和 3。两项 $\delta$ 分别是 2、3。再往输入方向看，第一层两条线的权重为 $1,-1$，以此加权就得到 $-1$。

把上式所有 $j$ 叠成列，$A^{\ell+1}$ 有 $d_{\ell+1}$ 行、$d_\ell$ 列。我们需要的是它的第 $j$ 列去和下一层误差做内积，于是写成

$$
\delta^\ell=\left((A^{\ell+1})^\top\delta^{\ell+1}\right)
\odot\phi_\ell'(a^\ell).
$$

这里假设激活逐坐标计算。层归一化和 Softmax 会把同一行的坐标耦合起来，此时要改用对应的雅可比转置乘向量，或用化简后的等价公式。

## 切换到一行一个样本 {#batch}

现在使用 [1.1 的行约定](https://iur33.github.io/dl-posttraining-handbook/#axes)，$W_\ell=(A^\ell)^\top$。以 $H_0=X$ 开始，$Z_\ell=H_{\ell-1}W_\ell+\mathbf1 b_\ell^\top$，$H_\ell=\phi_\ell(Z_\ell)$。记 $D_\ell=\partial L/\partial Z_\ell$，每行是一个样本的传播误差，包含损失的归约系数。

| 要算的量 | 乘法检查 | 结果 |
|---|---|---|
| 前向 $Z_\ell$ 的乘积 | $(N,d_{\ell-1})(d_{\ell-1},d_\ell)$ | $N\times d_\ell$ |
| $\nabla_{W_\ell}L$ | $(d_{\ell-1},N)(N,d_\ell)$ | $d_{\ell-1}\times d_\ell$ |
| $\nabla_{H_{\ell-1}}L$ | $(N,d_\ell)(d_\ell,d_{\ell-1})$ | $N\times d_{\ell-1}$ |
| $\nabla_{b_\ell}L$ | 沿 $N$ 加总 | $d_\ell$ |

$$
\nabla_{W_\ell} L=H_{\ell-1}^\top D_\ell,\qquad
\nabla_{b_\ell} L=D_\ell^\top\mathbf1,
$$
$$
D_{\ell-1}=(D_\ell W_\ell^\top)
\odot\phi'_{\ell-1}(Z_{\ell-1}).
$$

转置没有多记一条规则。先判断是一行还是一列样本，分清权重两条轴，找出要汇总的中间轴，最后检查结果是否与被求导量同形。若保留 PyTorch 的 $A$ 存储方式，权重梯度会写成 $D_\ell^\top H_{\ell-1}$，内容刚好是表里那一项的转置。

## 从头算一次 2 → 3 → 2 → 1 {#full}

取行输入 $X=[2,-1]$，两个隐藏层用 ReLU，末层线性。所有偏置初始化为零，但仍可训练。令目标 $y=1$，损失为半平方。给定三份权重

$$
W_1=\begin{bmatrix}1&2&-1\\0&1&1\end{bmatrix},\qquad
W_2=\begin{bmatrix}1&-1\\1&1\\-2&1\end{bmatrix},\qquad
W_3=\begin{bmatrix}1\\-2\end{bmatrix}.
$$

第一层，拿 $X$ 分别点乘三列，得 $Z_1=[2,3,-3]$，于是 $H_1=[2,3,0]$。第二层，第一列给 $2+3+0=5$，第二列给 $-2+3+0=1$，所以 $Z_2=H_2=[5,1]$。最后预测 $5-2=3$，损失为 $2$。

先算最后一层，$D_3=[3-1]=[2]$。把误差与上层输入做外积，再沿所有输出回传。

$$
\nabla_{W_3}L=\begin{bmatrix}5\\1\end{bmatrix}[2]
=\begin{bmatrix}10\\2\end{bmatrix},\qquad
D_2=[2,-4]\odot[1,1]=[2,-4].
$$

再算第二层。第二层的每个输出都接收三个输入，第一个输入 2 分别乘上两个误差，得到梯度第一行。

$$
\nabla_{W_2}L=\begin{bmatrix}4&-8\\6&-12\\0&0\end{bmatrix},\qquad
D_2W_2^\top=[6,-2,-8].
$$

现在会出现一个很容易漏掉的区别。$-8$ 是损失对 $H_1$ 第三项的导数。第一层第三个加权和为 $-3$，局部导数为零，所以它得到的 $\delta$ 为 0。

$$
D_1=[6,-2,-8]\odot[1,1,0]=[6,-2,0],
$$
$$
\nabla_{W_1}L=\begin{bmatrix}12&-4&0\\-6&2&0\end{bmatrix},\qquad
\nabla_X L=D_1W_1^\top=[2,-2].
$$

只有一个样本，因此三个偏置梯度分别为 $[6,-2,0]$、$[2,-4]$、$[2]$。别在算完第三层之后立刻更新 $W_3$，第二层需要前向时那一份 $W_3$。所有梯度都算完，才轮到优化器。

## 数值差分与自动微分各做了什么 {#ad}

如果想独立检查 $W_1$ 的左上角，先只改变它。给它一个小增量 $h$，第一层第一个输出增加 $2h$，第二层两项分别增加 $2h,-2h$，最终预测增加 $6h$。正负各试一次，只要激活状态没跨界，

$$
\frac{\tfrac12(2+6h)^2-\tfrac12(2-6h)^2}{2h}=12.
$$

这叫中心差分。一般光滑函数在三阶导数有界时截断误差为 $O(h^2)$，过小的 $h$ 还会使浮点相减损失精度。若恰好跨过 ReLU 的折点，差分可能得到 0.5，而代码在零点约定导数为 0。先避开这些点再验梯度。若有 $P$ 个参数、一次前向花费 $C$，逐参数检查约需 $2PC$ 的工作。只有在 $C$ 与 $P$ 同阶的场景里才简写为 $O(P^2)$。

自动微分（AD）直接组合已知基本操作的导数。试一个同时用到同一中间量两次的例子。

$$
u=x^2,\quad v=e^u,\quad s=u+v,\qquad
f=\sqrt{s}+\cos s.
$$

前向模式把 $\dot x$ 设成 1，边计算数值边传递沿该方向的变化率。反向模式先保存前向值，再从 $\bar f=1$ 出发，其中 $\bar s=\partial f/\partial s$。

| 前向模式 | 反向模式 |
|---|---|
| $\dot u=2x$ | $\bar s=1/(2\sqrt s)-\sin s$ |
| $\dot v=v\dot u$ | $\bar v=\bar s$ |
| $\dot s=\dot u+\dot v$ | $\bar u=\bar s+v\bar v$ |
| $\dot f=(1/(2\sqrt s)-\sin s)\dot s$ | $\bar x=2x\bar u$ |

两边都得到 $2x(1+e^{x^2})(1/(2\sqrt s)-\sin s)$。正向先汇合 $\dot u$ 和 $\dot v$，反向在 $\bar u$ 处把直接与间接两条路加起来。

若函数有 $n$ 个输入、$m$ 个输出，雅可比 $J$ 为 $m\times n$。一次普通前向模式给 $Jv$，取单位方向得到一列。一次普通反向模式给 $J^\top u$，选一个输出得到一行。逐个方向构造完整矩阵通常要 $n$ 次前向模式或 $m$ 次反向模式，向量化可以批处理方向。训练中有大量参数和一个标量损失，保存一次前向值后，一次反向就能得到整份参数梯度。神经网络的 BP 正是反向模式在这类计算图上的应用。

## 把手算写成循环 {#code}

<!-- code:bp -->

`states[i]` 记录第 $i$ 个权重接收的输入，`pre[i]` 记录该层激活之前的值。倒序循环使用当前 `delta` 求本层权重与偏置梯度，然后把梯度送回上一层，最后让两个列表恢复正序。`delta[rows,target] -= 1` 等效于减去独热目标，不需要额外构造整张表。这里要返回手算结果，不需要再次对这段手算过程求高阶导。

## 换成四分类网络，检查自己能否独立推完 {#practice}

设输入 3 维，隐藏层依次为 4 和 5 维，末层为 4 类。批量形状为 $N\times3$。不看代码写出三次前向、三份 $D$、三份权重与偏置梯度。先检查 $D_3=(P-Y)/N$，再看 $D_3W_3^\top$ 能否得到 $N\times5$。使用 $N=5$ 也许会掩盖一次错误转置，再换 $N=2$ 复核。

<!-- widget:questions -->

网页要求返回第一张图中的输入梯度。随后写 `labs/unit/bp.py`，用 `python -m labs.check bp` 检查手算的每一个中间梯度。下一节只讨论拿到梯度后怎样更新参数。

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [《动手学深度学习》前向传播、反向传播和计算图](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) 用于计算图、缓存和反向复用的基本框架。两组整数网络用于逐位置核对。
- [PyTorch Autograd 机制](https://docs.pytorch.org/docs/stable/notes/autograd.html) 解释前向保存的张量、计算图重建和不可导点的处理。
- [PyTorch 雅可比与海森矩阵教程](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html) 说明 $Jv$、$J^\top u$ 和多方向向量化。建议先在纸上把输入、输出数量分别标出来。

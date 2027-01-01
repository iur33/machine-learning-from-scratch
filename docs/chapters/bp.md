# 2.2　反向传播与计算图

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-bp)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#bp)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#bp/ide)

建议先读　[2.1 MLP 与激活函数](activations.md)　·　[1.3 Softmax 与交叉熵](softmax.md)

<details>
<summary>本节目录</summary>

- [01　第一遍只追踪一个数](#fork)
- [02　为什么引入传播误差 δ](#delta)
- [03　输出层何时可以直接做减法](#output)
- [04　隐藏层的下标从哪里来](#hidden)
- [05　切换到一行一个样本](#batch)
- [06　从头算一次 2 → 3 → 2 → 1](#full)
- [07　数值差分与自动微分各做了什么](#ad)
- [08　把手算写成循环](#code)
- [09　换成四分类网络，检查自己能否独立推完](#practice)
- [10　参考与阅读建议](#sources)

</details>
<!-- /book -->

同一个数被用了两次。它增大时，一条路让预测升高，另一条路却让预测降低。两条路一起作用，损失到底会怎么变？

<a name="fork"></a>

## 第一遍只追踪一个数

沿反传方向，把损失一侧传来的导数称为上游梯度。一个变量被两条路径使用时，它收到两份贡献，先相加再继续往输入传。

把两条支路中激活之前的数叫 $`u`$，激活后的数叫 $`h`$。这里使用 ReLU。输出是两个隐藏值的加权和，目标是 6，损失取平方差的一半。

```math
u_1=x,\quad u_2=3-x,\qquad
h_i=\max(0,u_i),
```
```math
\hat y=2h_1+3h_2,\qquad
L=\frac12(\hat y-6)^2.
```

设 $`x=2`$。那么 $`u_1=2`$、$`u_2=1`$，两个神经元都通过，$`\hat y=2\times2+3\times1=7`$，$`L=0.5`$。前向时先存下 $`u_1,u_2`$，稍后要判断哪条路能传回梯度。

从末尾开始，$`\partial L/\partial \hat y=7-6=1`$。给第一项 $`h_1`$ 加一点点，输出以 2 倍的速度变化，损失对 $`h_1`$ 的导数就是 $`1\times2=2`$。另一项得到 3。两个 ReLU 目前局部斜率都是 1，继续向前。

| 路径 | 损失到输出 | 输出到隐藏值 | ReLU 斜率 | 隐藏层输入对 $`x`$ 的导数 | 贡献 |
|---|---:|---:|---:|---:|---:|
| 经第一支 | 1 | 2 | 1 | 1 | 2 |
| 经第二支 | 1 | 3 | 1 | $`-1`$ | $`-3`$ |

两条路径对同一个 $`x`$ 的影响同时发生。把贡献加起来得到 $`\partial L/\partial x=2-3=-1`$。把 $`x`$ 增到 2.01，预测变成 $`6.99`$，损失变成 $`0.49005`$。差值约为 $`-0.01`$，斜率与刚才一致。这也解释了负号。此时预测比目标高一点，增大输入反而让预测更接近目标。

先从左往右读。输入 2 分成两路，到预测处合成 7，最后得到损失 0.5。再从右往左读“反向梯度”。这时框内的数字表示损失对该位置的导数。下路回到输入前还要乘 $`3-x`$ 的导数 $`-1`$。

<!-- book:widget:graph -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/bp-1.png">
  <img src="../images/figures/bp-1.png" width="100%" alt="图 2.2-1　一个输入分到两条路径">
</picture>

**图 2.2-1　一个输入分到两条路径。** 输入 2 经过两支 ReLU 后得到 2 和 1。预测为 7，目标为 6。反传到输入时，上路贡献 2，下路贡献 −3，相加得到 −1。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#bp/fork)
<!-- /book -->

把输入换成 4，先猜哪一支的贡献会消失。此时 $`u_2=3-4=-1`$，第二个 ReLU 关闭。只剩上路，预测为 8，损失对输入的导数为 $`(8-6)\times2=4`$。

> **沿一条路径连乘，在分叉返回同一个量时相加。** 反向传播会保存并复用已经汇总好的导数，这样同一段下游路径只需计算一次。

<a name="delta"></a>

## 为什么引入传播误差 δ

多层网络里，第 $`\ell`$ 层所有权重共享同一批上游导数。为了给一层中的每条连线求导，先给每个神经元算一个公共量。单个样本采用列向量，先明确下标方向。令第 $`\ell`$ 层输入宽度为 $`d_{\ell-1}`$，输出宽度为 $`d_\ell`$，$`A^\ell`$ 的**行号是接收者，列号是来源**。

先按输出占行的列向量约定写一个单元，$`a_1=b_1+A_{11}h_1+A_{12}h_2`$。改成样本按行存放时，右乘权重的第一列存的就是这两个系数。

```math
a_j^\ell=b_j^\ell+\sum_{i=1}^{d_{\ell-1}}A_{ji}^\ell h_i^{\ell-1},
\qquad
h_j^\ell=\phi_\ell(a_j^\ell).
```

定义 $`\delta_j^\ell=\partial L/\partial a_j^\ell`$。有些讲义用 $`z`$ 表示激活后的值，本节统一用 $`h`$，而 $`a`$ 表示进激活函数之前的加权和。由于 $`A_{ji}^\ell`$ 只直接影响本层的第 $`j`$ 个加权和，

```math
\frac{\partial L}{\partial A_{ji}^\ell}
=\frac{\partial L}{\partial a_j^\ell}
\frac{\partial a_j^\ell}{\partial A_{ji}^\ell}
=\delta_j^\ell h_i^{\ell-1},\qquad
\frac{\partial L}{\partial b_j^\ell}=\delta_j^\ell.
```

于是同一个神经元的所有入边都复用一个 $`\delta_j^\ell`$。输入是 0 的那条连线即使接收到很大的 $`\delta`$，本样本给它的权重梯度也仍为 0。偏置相当于始终收到输入 1。

<a name="output"></a>

## 输出层何时可以直接做减法

先按单样本、无权重、单位温度推导。对回归，假设固定方差高斯噪声可导出平方损失。对二分类，给定输入后的标签服从伯努利分布。对单选多分类，标签服从类别分布。它们的似然与损失关系见 [1.2](prob.md) 和 [1.3](softmax.md)。

| 最后一层 | 单样本损失 | 对加权和的导数 |
|---|---|---|
| 恒等映射 $`\hat y=a`$ | $`\tfrac12(a-y)^2`$ | $`a-y`$ |
| $`\hat y=\sigma(a)`$ | 二元交叉熵 | $`\hat y-y`$ |
| $`\hat y={\mathrm{softmax}}(a)`$ | 多分类交叉熵 | $`\hat y-y`$ |

第一行对平方求导消去一半。第二行用链式法则先得到对概率的导数，再乘 Sigmoid 导数。

```math
\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)
=-y(1-p)+(1-y)p=p-y.
```

第三行要用 Softmax 的所有偏导，不能把每类独立当成 Sigmoid。若改用 Sigmoid 接半平方损失，$`\delta=(p-y)p(1-p)`$。取 $`p=0.8,y=1`$，结果从 $`-0.2`$ 变为 $`-0.032`$。这就是为什么不能把“预测减真实”当作 $`\delta`$ 的定义。若框架对 $`N`$ 个样本、$`K`$ 个回归维度做普通均方，梯度还会多出 $`2/(NK)`$ 的系数。

二分类 $`L=-y\ln p-(1-y)\ln(1-p)`$ 对 p 求导得 $`(p-y)/[p(1-p)]`$，再乘 Sigmoid 斜率。多分类写作 $`-a_c+\ln\sum_j e^{a_j}`$，逐项求导得 $`p_k-\mathbf1[k=c]`$。

<a name="hidden"></a>

## 隐藏层的下标从哪里来

第 $`\ell`$ 层的 $`h_j^\ell`$ 进入下一层的每一个神经元。下一层第 $`k`$ 个加权和里有一项 $`A_{kj}^{\ell+1}h_j^\ell`$，其他项对 $`h_j^\ell`$ 求导全部消失。先汇总所有下一层误差，再穿过本层的激活。

```math
\frac{\partial L}{\partial h_j^\ell}
=\sum_{k=1}^{d_{\ell+1}}
\delta_k^{\ell+1} A_{kj}^{\ell+1},
```
```math
\boxed{
\delta_j^\ell=\phi_\ell'(a_j^\ell)
\sum_{k=1}^{d_{\ell+1}} A_{kj}^{\ell+1}\delta_k^{\ell+1}
}.
```

用图中的第一层验证一次。输出层只有一个加权和，$`\delta^{\rm out}=1`$，连接权重分别为 2 和 3。两项 $`\delta`$ 分别是 2、3。再往输入方向看，第一层两条线的权重为 $`1,-1`$，以此加权就得到 $`-1`$。

把上式所有 $`j`$ 叠成列，$`A^{\ell+1}`$ 有 $`d_{\ell+1}`$ 行、$`d_\ell`$ 列。我们需要的是它的第 $`j`$ 列去和下一层误差做内积，于是写成

权重有两行三列时，每个输入连到三个输出。先算 $`\sum_{k=1}^3 w_{jk}\delta_k`$ 再乘本单元斜率。$`\odot`$ 是对应位置相乘，不再对任何轴求和。

```math
\delta^\ell=\left((A^{\ell+1})^\top\delta^{\ell+1}\right)
\odot\phi_\ell'(a^\ell).
```

这里假设激活逐坐标计算。层归一化和 Softmax 会把同一行的坐标耦合起来，此时要改用对应的雅可比转置乘向量，或用化简后的等价公式。

逐元素激活只影响自己。第 2.5 节的层归一化会让同一行的数彼此影响，此时要收集所有路径，后文用雅可比矩阵统一写出。

<a name="batch"></a>

## 切换到一行一个样本

现在使用 [1.1 的行约定](axes.md)，$`W_\ell=(A^\ell)^\top`$。以 $`H_0=X`$ 开始，$`Z_\ell=H_{\ell-1}W_\ell+\mathbf1 b_\ell^\top`$，$`H_\ell=\phi_\ell(Z_\ell)`$。记 $`D_\ell=\partial L/\partial Z_\ell`$，每行是一个样本的传播误差，包含损失的归约系数。

两行样本给同一参数的贡献为 $`(H^\top D)_{ij}=H_{1i}D_{1j}+H_{2i}D_{2j}`$。若 D 已含平均系数，这里直接加。

| 要算的量 | 乘法检查 | 结果 |
|---|---|---|
| 前向 $`Z_\ell`$ 的乘积 | $`(N,d_{\ell-1})(d_{\ell-1},d_\ell)`$ | $`N\times d_\ell`$ |
| $`\nabla_{W_\ell}L`$ | $`(d_{\ell-1},N)(N,d_\ell)`$ | $`d_{\ell-1}\times d_\ell`$ |
| $`\nabla_{H_{\ell-1}}L`$ | $`(N,d_\ell)(d_\ell,d_{\ell-1})`$ | $`N\times d_{\ell-1}`$ |
| $`\nabla_{b_\ell}L`$ | 沿 $`N`$ 加总 | $`d_\ell`$ |

```math
\nabla_{W_\ell} L=H_{\ell-1}^\top D_\ell,\qquad
\nabla_{b_\ell} L=D_\ell^\top\mathbf1,
```
```math
D_{\ell-1}=(D_\ell W_\ell^\top)
\odot\phi'_{\ell-1}(Z_{\ell-1}).
```

转置没有多记一条规则。先判断是一行还是一列样本，分清权重两条轴，找出要汇总的中间轴，最后检查结果是否与被求导量同形。若保留 PyTorch 的 $`A`$ 存储方式，权重梯度会写成 $`D_\ell^\top H_{\ell-1}`$，内容刚好是表里那一项的转置。

<a name="full"></a>

## 从头算一次 2 → 3 → 2 → 1

取行输入 $`X=[2,-1]`$，两个隐藏层用 ReLU，末层线性。所有偏置初始化为零，但仍可训练。令目标 $`y=1`$，损失为半平方。给定三份权重

```math
W_1=\begin{bmatrix}1&2&-1\\0&1&1\end{bmatrix},\qquad
W_2=\begin{bmatrix}1&-1\\1&1\\-2&1\end{bmatrix},\qquad
W_3=\begin{bmatrix}1\\-2\end{bmatrix}.
```

第一层，拿 $`X`$ 分别点乘三列，得 $`Z_1=[2,3,-3]`$，于是 $`H_1=[2,3,0]`$。第二层，第一列给 $`2+3+0=5`$，第二列给 $`-2+3+0=1`$，所以 $`Z_2=H_2=[5,1]`$。最后预测 $`5-2=3`$，损失为 $`2`$。

先算最后一层，$`D_3=[3-1]=[2]`$。把误差与上层输入做外积，再沿所有输出回传。

$`W_3^\top=(1,-2)`$，乘 2 得 $`(2,-4)`$。$`W_2^\top`$ 的两行是 $`(1,1,-2)`$ 和 $`(-1,1,1)`$，按 2 和负 4 加权得 $`(6,-2,-8)`$。过门后按 6、负 2、0 加权 $`W_1^\top`$ 的行，得到 $`(2,-2)`$。外积是列乘行，两条样本各得一张梯度表，再相加。

```math
W_3^\top=[1,-2],\quad W_2^\top=\begin{bmatrix}1&1&-2\\[0pt]
-1&1&1\end{bmatrix},\quad W_1^\top=\begin{bmatrix}1&0\\[0pt]
2&1\\[0pt]
-1&1\end{bmatrix}.
```

```math
\nabla_{W_3}L=\begin{bmatrix}5\\1\end{bmatrix}[2]
=\begin{bmatrix}10\\2\end{bmatrix},\qquad
D_2=[2,-4]\odot[1,1]=[2,-4].
```

再算第二层。第二层的每个输出都接收三个输入，第一个输入 2 分别乘上两个误差，得到梯度第一行。

```math
\nabla_{W_2}L=\begin{bmatrix}4&-8\\6&-12\\0&0\end{bmatrix},\qquad
D_2W_2^\top=[6,-2,-8].
```

现在会出现一个很容易漏掉的区别。$`-8`$ 是损失对 $`H_1`$ 第三项的导数。第一层第三个加权和为 $`-3`$，局部导数为零，所以它得到的 $`\delta`$ 为 0。

```math
D_1=[6,-2,-8]\odot[1,1,0]=[6,-2,0],
```
```math
\nabla_{W_1}L=\begin{bmatrix}12&-4&0\\-6&2&0\end{bmatrix},\qquad
\nabla_X L=D_1W_1^\top=[2,-2].
```

只有一个样本，因此三个偏置梯度分别为 $`[6,-2,0]`$、$`[2,-4]`$、$`[2]`$。别在算完第三层之后立刻更新 $`W_3`$，第二层需要前向时那一份 $`W_3`$。所有梯度都算完，才轮到优化器。

<a name="ad"></a>

## 数值差分与自动微分各做了什么

如果想独立检查 $`W_1`$ 的左上角，先只改变它。给它一个小增量 $`h`$，第一层第一个输出增加 $`2h`$，第二层两项分别增加 $`2h,-2h`$，最终预测增加 $`6h`$。正负各试一次，只要激活状态没跨界，

```math
\frac{\tfrac12(2+6h)^2-\tfrac12(2-6h)^2}{2h}=12.
```

这叫中心差分。一般光滑函数在三阶导数有界时截断误差为 $`O(h^2)`$，过小的 $`h`$ 还会使浮点相减损失精度。若恰好跨过 ReLU 的折点，差分可能得到 0.5，而代码在零点约定导数为 0。先避开这些点再验梯度。若有 $`P`$ 个参数、一次前向花费 $`C`$，逐参数检查约需 $`2PC`$ 的工作。只有在 $`C`$ 与 $`P`$ 同阶的场景里才简写为 $`O(P^2)`$。

这里的 2 来自预测减目标 $`3-1`$。展开 $`f(x\pm h)=f(x)\pm hf'(x)+h^2f''(x)/2+O(h^3)`$，两边相减再除以 $`2h`$，余项为 $`O(h^2)`$。

自动微分（AD）直接组合已知基本操作的导数。试一个同时用到同一中间量两次的例子。

```math
u=x^2,\quad v=e^u,\quad s=u+v,\qquad
f=\sqrt{s}+\cos s.
```

前向模式把 $`\dot x`$ 设成 1，边计算数值边传递沿该方向的变化率。反向模式先保存前向值，再从 $`\bar f=1`$ 出发，其中 $`\bar s=\partial f/\partial s`$。

| 前向模式 | 反向模式 |
|---|---|
| $`\dot u=2x`$ | $`\bar s=1/(2\sqrt s)-\sin s`$ |
| $`\dot v=v\dot u`$ | $`\bar v=\bar s`$ |
| $`\dot s=\dot u+\dot v`$ | $`\bar u=\bar s+v\bar v`$ |
| $`\dot f=(1/(2\sqrt s)-\sin s)\dot s`$ | $`\bar x=2x\bar u`$ |

两边都得到 $`2x(1+e^{x^2})(1/(2\sqrt s)-\sin s)`$。正向先汇合 $`\dot u`$ 和 $`\dot v`$，反向在 $`\bar u`$ 处把直接与间接两条路加起来。

若函数有 $`n`$ 个输入、$`m`$ 个输出，雅可比 $`J`$ 为 $`m\times n`$。一次普通前向模式给 $`Jv`$，取单位方向得到一列。一次普通反向模式给 $`J^\top u`$，选一个输出得到一行。逐个方向构造完整矩阵通常要 $`n`$ 次前向模式或 $`m`$ 次反向模式，向量化可以批处理方向。训练中有大量参数和一个标量损失，保存一次前向值后，一次反向就能得到整份参数梯度。神经网络的 BP 正是反向模式在这类计算图上的应用。

取 $`f(x,y,z)=(x+2y,y+3z)`$，J 的两行为 $`(1,2,0)`$、$`(0,1,3)`$。$`Jv`$ 输入三个扰动、输出两个变化，$`J^\top u`$ 输入两个输出权重、返回三个输入梯度。

<a name="code"></a>

## 把手算写成循环

<!-- book:code:bp -->
<a name="code-bp"></a>

[查看源文件 `bp.py`](../../labs/solutions/bp.py)

```python
"""2.2 任意隐藏层数。数学右乘方向。完全手写交叉熵反传。"""
import torch


def manual(x, weights, biases, target):
    """x[N,D]，逐层权重 [入,出]、偏置 [出]，整数标签 [N]。
    隐层用 ReLU，末层输出原始分数。返回平均交叉熵、dX、按正序排列的 dW 和 db 列表。
    不得调用 backward / autograd.grad。零点处 ReLU 导数取 0。
    """
    if not weights or len(weights)!=len(biases):
        raise ValueError("每层都应有一份权重和一份偏置")
    states = [x]
    pre = []
    for i, (w, b) in enumerate(zip(weights,biases)):
        z = states[-1] @ w + b
        pre.append(z)
        if i+1 < len(weights):
            states.append(z.relu())
    logp = pre[-1].log_softmax(-1)
    rows = torch.arange(len(x), device=x.device)
    loss = -logp[rows,target].mean()
    delta = logp.exp()
    delta[rows,target] -= 1
    delta = delta / len(x)
    dw, db = [], []
    for i in reversed(range(len(weights))):
        dw.append(states[i].T @ delta)
        db.append(delta.sum(0))
        upstream = delta @ weights[i].T
        if i > 0:
            delta = upstream * (pre[i-1] > 0)
    return loss, upstream, dw[::-1], db[::-1]


def two_modes(x):
    """标量计算图 u=x²，v=exp(u)，f=sqrt(u+v)+cos(u+v)。返回前向传播导数与反向传播导数。"""
    u = x*x
    v = u.exp()
    s = u+v
    udot = 2*x
    vdot = v*udot
    sdot = udot+vdot
    fdot = sdot/(2*s.sqrt()) - s.sin()*sdot
    bar_s = 1/(2*s.sqrt()) - s.sin()
    bar_v = bar_s
    bar_u = bar_s + bar_v*v
    return fdot, bar_u*2*x
```

**预期输出 · 仅定义，不打印**

两层网络的权重形状分别为 [3,4] 和 [4,2]。manual 返回平均损失、输入梯度和逐层参数梯度，权重梯度仍按 [3,4]、[4,2] 排列。
<!-- /book -->

`states[i]` 记录第 $`i`$ 个权重接收的输入，`pre[i]` 记录该层激活之前的值。倒序循环使用当前 `delta` 求本层权重与偏置梯度，然后把梯度送回上一层，最后让两个列表恢复正序。`delta[rows,target] -= 1` 等效于减去独热目标，不需要额外构造整张表。这里要返回手算结果，不需要再次对这段手算过程求高阶导。

`rows=[0,1,2]` 与 `target=[2,0,1]` 配对选中 (0,2)、(1,0)、(2,1)，只改三个真类位置。两组下标按位置配对，不取所有组合。

<a name="practice"></a>

## 换成四分类网络，检查自己能否独立推完

设输入 3 维，隐藏层依次为 4 和 5 维，末层为 4 类。批量形状为 $`N\times3`$。不看代码写出三次前向、三份 $`D`$、三份权重与偏置梯度。先检查 $`D_3=(P-Y)/N`$，再看 $`D_3W_3^\top`$ 能否得到 $`N\times5`$。使用 $`N=5`$ 也许会掩盖一次错误转置，再换 $`N=2`$ 复核。

P 是 Softmax 概率，Y 是独热标签。若 N 和隐藏宽度恰好都为 5，误写成 $`W_3D_3^\top`$ 也能得到方阵。改用两条样本，错误的轴顺序就会暴露。

先用两层网络检查形状。输入 `[2,3]`，隐藏宽 4，类别数 2。输出误差 `[2,2]`，乘末层权重转置回到 `[2,4]`。两张权重梯度应分别为 `[3,4]` 和 `[4,2]`，再推广到多层。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 图中 x=2 时，为什么输入梯度是 −1？**

- A. 两条路径的梯度相乘
- B. 输出误差本来就是 −1
- C. 两条路径贡献分别为 2 和 −3

<details>
<summary>核对答案与理由</summary>

**C**　输出误差为 1，第二支对 x 的局部斜率为 −1，返回时要在同一输入处加起来。

</details>

**2. 一行一个样本，W₂ 是 3×2，D₂ 是 N×2。回到上一层先算什么？**

- A. D₂ W₂ᵀ
- B. W₂ᵀ D₂
- C. D₂ᵀ W₂

<details>
<summary>核对答案与理由</summary>

**A**　要沿当前层的两个输出求和，留下每个样本和三个上层特征。然后才乘上一层激活的导数。

</details>

**3. 函数有 1000 个标量输入和 3 个标量输出。逐方向构造完整雅可比，需要几次反向模式？**

- A. 1 次
- B. 3 次
- C. 1000 次

<details>
<summary>核对答案与理由</summary>

**B**　每次从一个单位输出方向出发得到一行。若只要求三个输出加权和的梯度，就只需一次。

</details>
<!-- /book -->

网页要求返回第一张图中的输入梯度。随后写 `labs/unit/bp.py`，用 `python -m labs.check bp` 检查手算的每一个中间梯度。下一节只讨论拿到梯度后怎样更新参数。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-bp"></a>

#### 两层网络对输入的梯度

一个标量 x 先变成 u_i = w_i x + b_i，再过 ReLU。输出是所有 v_i ReLU(u_i) 的和，损失为输出与标量目标 y 的差的平方的一半。返回对 x 的导数。零点取 ReLU 导数 0。

- x · 标量输入
- w · 各隐藏单元的输入权重
- b · 隐层偏置
- v · 输出层权重，与 w、b 等长
- y · 目标值

标量 dL/dx。

```python
def solve(x, w, b, v, y):
    # 先存下每个隐藏单元激活前的值。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#bp/ide/bp)

**两支汇合**

输入　`[2,[1,-1],[0,3],[2,3],6]`

输出　`-1`

两个激活为 2 和 1，输出 7，局部斜率合计 −1。

<details>
<summary>逐步提示</summary>

1. 先存下每个隐藏单元激活前的值。
2. 只让正通路回传。把各条路径的贡献相加，最后乘预测误差。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**两支汇合**

```json
{"input":[2,[1,-1],[0,3],[2,3],6],"expected":-1}
```

两个激活为 2 和 1，输出 7，局部斜率合计 −1。

**关闭一支**

```json
{"input":[1,[2,-1],[0,-1],[3,100],4],"expected":12}
```

第二条路径应被 ReLU 截掉。

**恰好为零**

```json
{"input":[0,[2],[0],[3],1],"expected":0}
```

这里采用零点导数为 0 的约定。

**非零偏置**

```json
{"input":[-2,[-2,1],[1,0],[-1,1],-3],"expected":-4}
```

先算带偏置的中间量，输出为 −5。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, w, b, v, y):
    z = [a*x+c for a,c in zip(w,b)]
    pred = sum(t*max(u,0) for t,u in zip(v,z))
    return (pred-y)*sum(a*t for a,t,u in zip(w,v,z) if u>0)
```

</details>

**完整手写任务**　补全 [labs/unit/bp.py](../../labs/unit/bp.py)，从 仓库或练习包根目录运行 `python -m labs.check bp`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》前向传播、反向传播和计算图](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) 用于计算图、缓存和反向复用的基本框架。两组整数网络用于逐位置核对。
- [PyTorch Autograd 机制](https://docs.pytorch.org/docs/stable/notes/autograd.html) 解释前向保存的张量、计算图重建和不可导点的处理。
- [PyTorch 雅可比与海森矩阵教程](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html) 说明 $`Jv`$、$`J^\top u`$ 和多方向向量化。建议先在纸上把输入、输出数量分别标出来。

<!-- book:footer -->
---

← 上一节 [2.1 MLP 与激活函数](activations.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.3 SGD 到 AdamW](adam.md) →
<!-- /book -->

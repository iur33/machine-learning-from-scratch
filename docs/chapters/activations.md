# MLP 与激活函数

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#activations) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#activations/ide) · [手写接口](../../labs/unit/activations.py) · [参考实现](../../labs/solutions/activations.py) <!-- handbook-navigation -->

两个开关控制一盏灯。只有一个开关打开时灯亮，两个都开或都关时灯灭。一个线性分类器能学会这四种情况吗？这一节从这个问题出发，看到神经元之间加上非线性后，网络究竟多了哪种能力。

<!-- widget:activations -->

## 堆很多层，为什么还是一条直线 {#linear}

把两个开关写成 $x=(x_1,x_2)^\top$，每一项是 0 或 1。单个感知机先算 $s=w_1x_1+w_2x_2+b$，再按 $s>0$ 判灯亮。四行数据要求它同时满足

$$
b\le0,\qquad
w_1+b>0,\qquad
w_2+b>0,\qquad
w_1+w_2+b\le0.
$$

两个严格正的不等式相加，要求 $w_1+w_2+2b>0$。另外两个不等式相加却要求同一个量不大于 0。矛盾说明这样的权重不存在。即便把分数交给 Sigmoid 后按 0.5 阈值分类，边界也没有变。

多层感知机（MLP）把一层的输出当作下一层的输入。若中间只做两次仿射变换，对单个行样本展开有

$$
(x^\top W_1+b_1^\top)W_2+b_2^\top
=x^\top(W_1W_2)+(b_1^\top W_2+b_2^\top).
$$

右边仍可合并成一套权重和偏置。增加深度可以改变参数化方式，若中间很窄还会限制乘积的秩，单靠这个操作无法解决刚才的线性不可分问题。

## 两个 ReLU 如何算出异或 {#xor}

ReLU 取 $R(u)=\max(0,u)$，正半轴原样通过，负半轴归零。先把两个开关相加得到 $s=x_1+x_2$。第一个神经元输出 $h_1=R(s)$，第二个输出 $h_2=R(s-1)$。最后令 $\hat y=h_1-2h_2$。当 $s$ 越过 1，第二个神经元才开始抵消第一个神经元的增长。

| $x_1,x_2$ | $s$ | $h_1$ | $h_2$ | $\hat y$ |
|---|---:|---:|---:|---:|
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 1 | 0 | 1 |
| 1, 0 | 1 | 1 | 0 | 1 |
| 1, 1 | 2 | 2 | 1 | 0 |

把四种输入按行叠起来，$X$ 形状为 $4\times2$，$H$ 为 $4\times2$。矩阵表达式如下，$R$ 对每个元素分别操作。

$$
W_1=\begin{bmatrix}1&1\\1&1\end{bmatrix},\qquad
b_1^\top=[0,-1],\qquad
W_2=\begin{bmatrix}1\\-2\end{bmatrix}.
$$
$$
H=R(XW_1+\mathbf1 b_1^\top),\qquad
\hat Y=HW_2\in\mathbb R^{4\times1}.
$$

若在最后再加一个 ReLU，这四行的数值不会改变。但在输出恰为零的点上，反传结果可能不同。验证一张真值表只说明存在这样一组参数。即使满足通用逼近定理的条件，定理也不保证随机初始化后一定能通过有限次更新找到需要的参数，更不保证在未见输入上表现好。

## 用导数看一个神经元还能不能学习 {#local}

反传到某个神经元时，设它的上游梯度为 $g=\partial L/\partial h$，且 $h=\phi(u)$，则 $\partial L/\partial u=g\phi'(u)$。当 $u<0$，ReLU 的局部导数为 0，任务损失沿这条支路回不到前面的参数。若对所有训练样本都长期如此，这个单元就很难从这条路径恢复。$u=0$ 处左右导数不同，代码约定取 0。

Sigmoid 将输入压到 $(0,1)$，导数为 $\sigma(u)(1-\sigma(u))$，最大只有 $1/4$。它很适合表示开关比例或二分类概率。若深层隐变量反复乘小导数，梯度可能衰减。$\tanh u$ 允许负输出，导数为 $1-\tanh^2u$，大幅值时也会趋向饱和。

回到图上，切到“局部导数”。把标线拖到 $-1$。三种函数对这个负数的处理不同，斜率甚至可能是负的。

## GELU 与 SiLU 的负半轴 {#smooth}

记 $\Phi(u)=P(Z\le u)$ 为标准正态随机变量 $Z$ 的累积分布函数，$\varphi(u)=e^{-u^2/2}/\sqrt{2\pi}$ 为它的密度。GELU 用 $u$ 自己决定的比例 $\Phi(u)$ 缩放输入。这里计算的是一个确定值，前向不抽随机数。

$$
\operatorname{GELU}(u)=u\Phi(u),\qquad
\operatorname{GELU}'(u)=\Phi(u)+u\varphi(u).
$$

求导用乘法法则，第二项来自积分上限的变化。$u=-1$ 时，函数值约为 $-0.1587$，导数为 $0.1587-0.2420\approx-0.0833$。实现时可以用误差函数 $\operatorname{erf}$，因为 $\Phi(u)=(1+\operatorname{erf}(u/\sqrt2))/2$。一些库也提供双曲正切近似，严格对数值时需选同一版本。

SiLU 是把输入乘以自身的 Sigmoid，也常称为参数取 1 的 Swish。代入 Sigmoid 的导数便能算出

$$
\operatorname{SiLU}(u)=u\sigma(u),\qquad
\operatorname{SiLU}'(u)=\sigma(u)+u\sigma(u)(1-\sigma(u)).
$$

在 $-1$ 处，函数值约为 $-0.2689$，导数约为 $0.0723$。若上游梯度是 2，ReLU、GELU、SiLU 对输入的梯度依次为 0、约 $-0.1666$、约 $0.1447$。更平滑的函数也可能在某些区间斜率很小，不能据此保证深网一定好训练。

## 从单个激活到两路相乘 {#swiglu}

Transformer 的前馈层通常在同一词元的特征之间计算。先把输入的所有前导轴暂时合成 $N$ 行，特征宽度记为 $D$，中间宽度为 $F$。SwiGLU 从同一行输入得到一份门信号和一份内容，最后按坐标相乘。

| 项 | 乘法 | 形状 |
|---|---|---|
| 门分数 | $G=XW_g$ | $(N,D)(D,F)\to(N,F)$ |
| 内容 | $U=XW_u$ | $(N,D)(D,F)\to(N,F)$ |
| 门控结果 | $M=\operatorname{SiLU}(G)\odot U$ | $N\times F$ |
| 压回原宽度 | $Y=MW_d$ | $(N,F)(F,D)\to(N,D)$ |

$\odot$ 表示相同坐标相乘，没有消掉某一条轴。若 $G=(0,1,-1)$、$U=(4,2,-2)$，得到 $M\approx(0,1.4621,0.5379)$。第三项中负数乘负数变成正数。SiLU 的输出也能大于 1，所以不能把这个门解释为概率。考虑一个坐标 $m=\operatorname{SiLU}(g)u$，反传会分成两条路。

$$
\frac{\partial L}{\partial g}=\frac{\partial L}{\partial m}u\,\operatorname{SiLU}'(g),\qquad
\frac{\partial L}{\partial u}=\frac{\partial L}{\partial m}\operatorname{SiLU}(g).
$$

忽略偏置，普通中间宽度为 $4D$ 的两层前馈网络有 $8D^2$ 个参数。SwiGLU 有三块矩阵共 $3DF$ 个参数。若想保持近似相同参数量，可以令 $F\approx8D/3$，再根据实现需要取整。比较两种激活的效果时，若固定相同中间宽度，参数量已经一起变化。

## 手写时分清两个乘号 {#code}

<!-- code:activations -->

`x @ gate` 的输出是每个位置对一组可学习方向的投影，`g * g.sigmoid() * v` 才是逐坐标运算。两份分支交换后形状完全一样，数值会变。核对时要用不同的 `gate` 和 `up`，并比较两份权重各自的梯度。

## 改掉一个偏置再试试 {#practice}

把异或网络第二个偏置从 $-1$ 改成 $-0.5$。输入 $(0,1)$ 时，第二个神经元输出 0.5，最终输出变成 0。试着画出 $s$ 从 0 到 2 时两种网络的折线，指出斜率在哪变号。

<!-- widget:questions -->

先在网页实现门控乘法，再在 `labs/unit/activations.py` 里写异或、GELU 和完整 SwiGLU。运行 `python -m labs.check activations`。下一节将两条分支接回同一输入，看它为什么需要收到两份梯度。

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [《动手学深度学习》多层感知机](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html) 用于连续仿射层合并与激活函数的动机。
- [GELU 原论文](https://arxiv.org/pdf/1606.08415) 和 [Searching for Activation Functions](https://arxiv.org/pdf/1710.05941) 分别给出高斯门和 Swish 的形式。这里对比同一负输入的局部导数。
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) 提供门控前馈层与相近参数预算的比较方式。[第 4.5 节](https://iur33.github.io/dl-posttraining-handbook/#block) 会把它接到残差分支上。

# 矩阵、转置与广播

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#axes) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#axes/ide) · [手写接口](../../labs/unit/axes.py) · [参考实现](../../labs/solutions/axes.py) <!-- handbook-navigation -->

一张表里有两套房，每套房用三个数字描述。你想同时估计售价和月租。怎样给每套房的每个预测值配上正确的特征，又怎样从两套房的误差里修正同一个权重？试着点下面结果矩阵的右上角。

<!-- widget:affine -->

## 从一个预测值到整张表 {#product}

设面积、房龄和到车站的距离都已经换成相对平均值的量，所以会有负数。为了手算，下面的权重和价格也用教学单位。一个样本先写成列向量 $x\in\mathbb R^3$，第 $k$ 个预测有权重列 $w_k$ 和标量偏置 $b_k$。面积每多一个单位、其他量不变，预测变化 $w_{1k}$。把三项变化加到起点 $b_k$ 上，就是 $z_k=x^\top w_k+b_k$。

把每套房的 $x^\top$ 一行行叠起来，把不同任务的 $w_k$ 一列列拼起来。令 $N$ 为样本数，$D$ 为输入特征数，$K$ 为输出数。

| 对象 | 形状 | 取一个位置时问什么 |
|---|---|---|
| $X$ | $N\times D$ | 第 $i$ 个样本的第 $j$ 个特征是多少 |
| $W$ | $D\times K$ | 这个特征在第 $k$ 个输出上占多大权重 |
| $b$ | $K$ | 每个输出从哪里起算 |
| $Z$ | $N\times K$ | 样本 $i$ 的任务 $k$ 预测多少 |

$$
Z=XW+\mathbf1_N b^\top,\qquad
z_{ik}=\sum_{j=1}^D x_{ij}w_{jk}+b_k.
$$

向量 $\mathbf1_N$ 的 $N$ 个分量都是 1。乘上 $b^\top$ 就复制出 $N$ 个相同的偏置行。严格说，这是在做仿射变换。纯线性变换必须把原点送到原点，带偏置的变换可以把原点移走。

$$
X=\begin{bmatrix}1&2&-1\\3&0&1\end{bmatrix},\qquad
W=\begin{bmatrix}2&-1\\1&3\\-1&2\end{bmatrix},\qquad
b=\begin{bmatrix}1\\-2\end{bmatrix}.
$$

第一套房的第二项先算 $1(-1)+2(3)+(-1)2=3$，再加偏置 $-2$ 得到 1。图中前向页展示到乘积为止。你再把偏置加到每一行。

$$
XW=\begin{bmatrix}5&3\\5&-1\end{bmatrix},\qquad
Z=\begin{bmatrix}6&1\\6&-3\end{bmatrix}.
$$

> 写乘法前，先认出一行代表谁，再问中间哪条轴要相加。这里消掉三个输入特征，每套房留下两个输出。

## 为什么库里的权重反过来了 {#layout}

如果你把一个样本写成列，$W^\top x$ 产生 $K$ 个数。把结果转置就有 $(W^\top x)^\top=x^\top W$。转置只交换两个下标，连乘转置后顺序会颠倒。PyTorch 的 `nn.Linear(D,K)` 给每个输出存一行权重 $A=W^\top$，因此输入最后一维是 $D$ 时执行 `x @ A.T + b`。这也解释了 [LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora) 里为什么常见 $BA$，而另一种推导把两个待学矩阵按相反顺序右乘。

再看三个很像的对象。`x[0]` 的形状为 `[3]`，没有独立的行轴，转置不产生 `[3,1]`。`x[:1]` 保留一行，形状为 `[1,3]`。`x[0,:,None]` 才有三行一列。如果以后遇到 $[B,T,D]$，先分清批量、位置、特征。`transpose(-2,-1)` 只交换后两轴，`.T` 用在高维张量上会把轴的顺序全部反过来。

## 广播能让错误悄悄通过 {#broadcast}

广播指的是两份数据形状不完全相同，按规则重复使用某些值来逐项运算。从末轴往前对齐，每对长度要么相等，要么其中一个为 1。短的形状左边补 1。

假设误把标签存成 $[2,1]$，预测存成 $[2]$。本来想比较 $[3,7]$ 和 $[2,5]$，预期两个残差 $1,2$。按列标签减行预测实际得到

$$
\begin{bmatrix}3\\7\end{bmatrix}
-\begin{bmatrix}2&5\end{bmatrix}
=\begin{bmatrix}1&-2\\5&2\end{bmatrix}.
$$

均方误差从 $(1+4)/2=2.5$ 变成 $(1+4+25+4)/4=8.5$。训练仍然能更新，目标已经改成跨样本比较了。回归算损失前先断言两者完全同形，或有意识地只删最后的单例轴。如果写 `squeeze()`，最后一批只剩一个样本时，样本轴也可能消失。

标准化反过来需要广播。对 $X$ 的每一列分别减去训练均值，除以训练标准差。第一列为 $[1,3]$，总体均值为 2，方差为 $((1-2)^2+(3-2)^2)/2=1$。保留 `keepdim=True` 后均值形状为 $[1,3]$，每行减的都是同一套数。若用样本方差，分母变成 $N-1$，本列标准差就会变成 $\sqrt2$。这两种约定不可混用。

## 对一个权重求导，转置就有了理由 {#derivative}

设最终损失 $L$ 是标量。上游已经传回 $G_{ik}=\partial L/\partial z_{ik}$，形状与 $Z$ 相同。问 $w_{12}$ 增大一点会怎样。它只作用于第二个输出，样本 1 的该输出变化率为 1，样本 2 的变化率为 3。取 $G=\begin{bmatrix}1&-2\\3&1\end{bmatrix}$，对总损失的贡献就是 $1(-2)+3(1)=1$。

推广到第 $j$ 个输入和第 $k$ 个输出。对每个样本，求导消去与该权重无关的项，再加起所有路径。

$$
\frac{\partial z_{ik}}{\partial w_{jk}}=x_{ij},\qquad
\frac{\partial L}{\partial w_{jk}}
=\sum_{i=1}^N x_{ij}G_{ik}.
$$

$X$ 的第 $j$ 列和 $G$ 的第 $k$ 列要沿样本相乘再相加。把前一列转成行才是矩阵乘法。换一个问题，输入 $x_{ij}$ 影响同一行的所有输出，对它求导就要沿 $k$ 汇总。

$$
\boxed{\nabla_W L=X^\top G},\qquad
\nabla_X L=GW^\top,\qquad
\nabla_b L=G^\top\mathbf1_N.
$$

$$
\nabla_W L=\begin{bmatrix}10&1\\2&-4\\2&3\end{bmatrix},\qquad
\nabla_X L=\begin{bmatrix}4&-5&-5\\5&6&-1\end{bmatrix},\qquad
\nabla_b L=\begin{bmatrix}4\\-1\end{bmatrix}.
$$

三份梯度各自和被求导的量同形。若上游已经来自批平均损失，$G$ 里含有 $1/N$，此处再平均一次会把学习信号缩小 $N$ 倍。

## 把样本轴和时间轴一起收集 {#code}

<!-- code:axes -->

`reshape(-1,D)` 把同一层权重在不同样本、位置上的使用次数合并为行数。求权重梯度时这些贡献都要相加。求输入梯度时各位置仍是各自的输入，保留原轴。`standardize` 用 1 替代常数列的零分母，训练时该列居中后全零。应用到验证集时要复用训练均值和尺度，详见 [分组验证](https://iur33.github.io/dl-posttraining-handbook/#metric)。

## 留一个位置给自己算 {#practice}

把上游 $G$ 的右上角从 $-2$ 改成 0。先圈出会变化的梯度元素，再点图检查原值。你应得到权重第二列增加 $[2,4,-2]^\top$，偏置第二项增加 2，输入第一行增加 $[-2,6,4]$。

<!-- widget:questions -->

网页里只用列表把梯度汇总到权重。再独立写 `labs/unit/axes.py`，用 `python -m labs.check axes` 对照自动求导。下一节从“误差要怎么量”开始解释为什么只改一个样本的预测，损失变化有时很大。

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [《动手学深度学习》线性代数](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) 用行列内积解释乘法，并展示按轴求和、保留维度。这里沿用它的轴分析方法，再把同一组数据用到反传。
- [PyTorch 广播语义](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) 给出从末轴对齐的条件。上面的回归反例可以用两行张量复核。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 标明权重存储顺序以及允许任意多个前导输入轴。

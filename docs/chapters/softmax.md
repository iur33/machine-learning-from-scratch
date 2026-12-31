# Softmax 与多分类交叉熵

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#softmax) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#softmax/ide) · [手写接口](../../labs/unit/softmax.py) · [参考实现](../../labs/solutions/softmax.py) <!-- handbook-navigation -->

一张图只能属于猫、狗、车三类中的一类。模型给了三个分数，最大的那个是猫，真实标签却是狗。我们要知道它错得多严重，还要知道三个分数分别该怎么动。先拖动一个分数，留意另外两个概率也跟着变化。

<!-- widget:softmax -->

## 分数为什么要先取指数 {#scores}

一个样本用 $D$ 个特征描述，分类器为 $C$ 个类别产生 $C$ 个实数。这些还没归一化的分数叫 logits。直接除以总和会遇到两个问题。比如 $(-2,1,1)$ 的和为 0，而 $(-2,1,2)$ 除完仍有负数。

我们希望分数越大概率越大，分数之差可解释为相对偏好。指数把任意有限实数变成正数，又能把加法变成乘法。先用指数作权重，再除以全部权重之和，得到给定当前输入时的类别概率模型。

$$
p_i=P_\theta(Y=i\mid x)=\frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}},\qquad
\frac{p_i}{p_j}=e^{z_i-z_j}.
$$

这里 $Y$ 是随机类别，$\theta$ 表示模型参数。若猫的分数比狗高 $\log 2$，它们的概率比就是 2。加一个新的候选类别会同时挤压原来各类的概率，二者的比值在原分数不动时仍是 2。这是这种建模选择带来的性质。多标签任务里，一张图可以同时有猫和狗，每个标签可单独设伯努利概率，不能强制它们加起来等于 1。

| 量 | 形状 | 每一行表示什么 |
|---|---|---|
| $X$ | $N\times D$ | 一个样本的特征 |
| $W$ | $D\times C$ | 一个输入特征对各类别的权重 |
| $Z=XW+\mathbf1 b^\top$ | $N\times C$ | 一个样本的所有类别分数 |
| $P,Y_{\rm onehot}$ | $N\times C$ | 预测分布与独热目标 |
| 整数标签 $t$ | $N$ | 每个样本的正确类别编号 |

本节手算按顺序说第一类、第二类，代码编号从 0 开始。对每一行独立做 Softmax。若沿样本轴做，你把另一张图也放进了当前图片的分母。

## 三个分数只算一次 {#one}

取 $z=(\log 2,0,0)$。指数为 $(2,1,1)$，和为 4，所以 $p=(1/2,1/4,1/4)$。真实类别是第二类，独热向量 $y=(0,1,0)$ 把一次离散观测写成三个指示量。

$$
P_\theta(Y=t\mid x)=\prod_i p_i^{y_i}=p_t,
$$
$$
L=-\log p_t=-\sum_i y_i\log p_i
=-\log(1/4)=\log4\approx1.3863.
$$

这是观测标签在模型下的负对数似然，也是目标分布与模型之间的交叉熵。给正确答案的概率越小，损失越大。从 $1/4$ 提到 $1/2$，损失少 $\log2$。从 $1/2$ 提到 1 也少 $\log2$。对数对相同的概率倍数变化给出相同的差值。若各样本标签在给定输入和参数后独立，联合似然相乘，负对数相加，实作中常对有效样本再取平均。

## 第一条推导，从对数分母直接求导 {#short}

令 $S=\sum_i e^{z_i}$，注意 $S$ 依赖所有分数。对一个样本，允许 $y$ 是任意固定的归一化目标。先展开每一项。

$$
\log p_i=z_i-\log S,
$$
$$
L=-\sum_i y_i z_i+\left(\sum_i y_i\right)\log S
=-\sum_i y_i z_i+\log S.
$$

对 $z_k$ 求偏导，第一项仅保留下标 $k$。第二项先对对数求导，再对 $S$ 求导。分母里只有 $e^{z_k}$ 依赖这个分数。

$$
\frac{\partial L}{\partial z_k}=-y_k+\frac{1}{S}\frac{\partial S}{\partial z_k}
=-y_k+\frac{e^{z_k}}S.
$$
$$
\boxed{\nabla_z L=p-y=(0.5,-0.75,0.25)}
$$

假如直接对三个分数做步长 0.1 的梯度下降，它们的改变量为 $(-0.05,+0.075,-0.025)$。第二类向上走，第一类向下走得比第三类多。真实神经网络更新的是共享权重，一个样本还会受其他样本影响。三个梯度之和为 0，正好对应把全部分数加同一个数时概率不变。

## 第二条推导，把每条路径写清楚 {#jacobian}

你可能会问，正确类别以外的 $y_i$ 全为 0，它们的分数怎么还会收到梯度？先计算概率对分数的导数。令 $\delta_{ik}$ 在 $i=k$ 时为 1，其他情况为 0。对分子和分母用商法则。

$$
\frac{\partial p_i}{\partial z_k}
=\frac{\delta_{ik}e^{z_i}S-e^{z_i}e^{z_k}}{S^2}
=p_i(\delta_{ik}-p_k).
$$

同类分量导数是 $p_i(1-p_i)$，异类分量是 $-p_i p_k$。把所有结果排成雅可比矩阵 $J$，第 $i$ 行描述第 $i$ 个输出随各输入的变化率。

$$
J=\operatorname{diag}(p)-pp^\top
=\frac1{16}\begin{bmatrix}
4&-2&-2\\-2&3&-1\\-2&-1&3
\end{bmatrix}.
$$

损失对概率的导数为 $-y_i/p_i$。由于概率为正，可以和上式中的 $p_i$ 约掉。现在把所有从 $z_k$ 到损失的路径相加。

$$
\frac{\partial L}{\partial z_k}
=\sum_i\frac{-y_i}{p_i}p_i(\delta_{ik}-p_k)
=-y_k+p_k\sum_i y_i.
$$

例子里 $\nabla_p L=(0,-4,0)$，乘上 $J^\top$ 等于把雅可比第二行乘以 $-4$ 再写成列。结果仍为 $(0.5,-0.75,0.25)^\top$。错误类别通过**共同的分母**影响真实类别。大词表有数万个输出，实际实现会利用这个化简，避免构造完整的 $C\times C$ 矩阵。

## 从一个样本回到每个参数 {#parameters}

把所有 $p-y$ 按行叠起来。若训练目标是 $N$ 个样本的平均损失，记 $G=(P-Y_{\rm onehot})/N$。由 [矩阵求导](https://iur33.github.io/dl-posttraining-handbook/#axes/derivative) 得到

$$
\nabla_W L=X^\top G,\qquad
\nabla_b L=G^\top\mathbf1_N,\qquad
\nabla_X L=GW^\top.
$$

一个样本取 $x=(2,-1)^\top$，此时 $X$ 为 $1\times2$，$G$ 为 $1\times3$，$X^\top G$ 把这两个输入特征分别乘上同一行类别梯度。

$$
\nabla_W L=\begin{bmatrix}
1&-1.5&0.5\\
-0.5&0.75&-0.25
\end{bmatrix}.
$$

第二个特征为负，所以第二行权重梯度的符号反过来。把 $p-y$ 直接当成权重梯度会漏掉这一步。

## 什么时候不能照抄预测减真实 {#limits}

- 温度 $T>0$ 把输入改成 $z/T$。重新计算 $p$ 后，对原始 $z$ 还要乘 $1/T$。图中调整温度，既能改变分布，也能改变导数的尺度。
- 标签平滑用 $y'=(1-\epsilon)y+\epsilon\mathbf1/C$。取 $\epsilon=0.3$，目标变成 $(0.1,0.8,0.1)$。它仍然归一，所以在 $T=1$ 时梯度为 $p-y'$。
- 类别加权时令 $a_i=w_i y_i$。未归约的损失为 $-\sum_i a_i\log p_i$，梯度变为 $p\sum_i a_i-a$。整数标签的加权批平均还要检查框架用的是样本数还是有效目标的权重之和。
- 换成 $\tfrac12\|p-y\|^2$，对 $p$ 求导仍给 $p-y$，对 $z$ 求导却要乘 $J^\top$。同一个字母写“输出激活”容易把求导对象混掉。

> 一条可以直接核对的条件是：单样本、单位温度、目标分布归一且固定、无额外加权、Softmax 接交叉熵。此时对原始分数的梯度才直接写作 $p-y$。

## 让大分数也能计算 {#code}

$z=(1000,0,-1000)$ 时，直接算 $e^{1000}$ 会溢出。减去每行最大值 $m$，分子分母都除以 $e^m$，概率不变。真实标签若是最后一类，先算概率再取对数仍可能得到 $\log0$。应直接算对数概率。

$$
\log p_i=(z_i-m)-\log\sum_j e^{z_j-m}.
$$

右边的指数至多为 1，和至少为 1。最后一类的对数概率约为 $-2000$，它仍是一个可表示的数。

<!-- code:softmax -->

`max(..., keepdim=True)` 留下 $[N,1]$ 便于按行相减。`sum(1).mean()` 先把类别贡献相加，再对样本平均。直接对 $N\times C$ 个元素取平均会额外除以 $C$。训练时把 logits 直接交给 `F.cross_entropy`，它在内部完成对数归一化。对它传一次 Softmax 的结果会再次归一化。

```python
import math
import torch
import torch.nn.functional as F

z = torch.tensor([[math.log(2), 0., 0.]], dtype=torch.float64,
                 requires_grad=True)
loss = F.cross_entropy(z, torch.tensor([1]))
loss.backward()
print(loss.item(), z.grad)     # 1.38629，[[0.5, -0.75, 0.25]]
```

## 先推一遍，再用三个办法验算 {#practice}

合上上面的推导，把真实类别换成第一类。写出概率、损失和三个梯度。再用 $L(z+he_k)$ 与 $L(z-he_k)$ 的差除以 $2h$，检查第一个分量。取双精度和 $h=10^{-5}$，它应接近 $-0.5$。

<!-- widget:questions -->

网页练习只给一个样本和整数标签。继续完成 `labs/unit/softmax.py`，执行 `python -m labs.check softmax`。测试会比较解析式、自动求导和中心差分，还会换上软标签和不同温度。下一节解释为什么软标签的交叉熵在预测完全一致时仍可能大于零。

这里还可以运行 `python -m labs.gradients softmax`，用[中心差分](https://iur33.github.io/dl-posttraining-handbook/#setup/gradients)检查三个坐标。把表中三行相加，为什么和应当为零？

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [《动手学深度学习》Softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html) 从类别似然推到交叉熵和梯度。本节增加同一组数字的雅可比核对。
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用来区分类别编号、概率目标、归约和类别权重。遇到三维张量时尤其要看类别轴。
- [Stanford CS229 讲义](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) 从指数族角度解释多分类逻辑回归，可用来进一步理解为什么用分数差描述概率比。

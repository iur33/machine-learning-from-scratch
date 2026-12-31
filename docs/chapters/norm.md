# 初始化、BatchNorm、LayerNorm 与 RMSNorm

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#norm) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#norm/ide) · [手写接口](../../labs/unit/norm.py) · [参考实现](../../labs/solutions/norm.py) <!-- handbook-navigation -->

把一批句子送进模型，某个位置有三个特征。它在做归一化时，会借用下一句话的数吗？会看到后面的词吗？点一下图中第一行的 3，切换三种方法，看绿色区域究竟覆盖了谁。

<!-- widget:norm -->

## 为什么初始权重也要考虑输入宽度 {#init}

先把归一化放一边。一个神经元有 $d_{\rm in}$ 个输入。输入是随机变量 $x_j$，权重为 $w_j$，先假设二者独立，权重之间也独立且均值为 0，暂时忽略偏置。每个输入的二阶矩为 $q=\mathbb E[x_j^2]$，每个权重的方差为 $s^2$。单个神经元的加权和为 $a=\sum_j w_jx_j$。

展开平方，交叉项含独立零均值权重的乘积，其期望为零，剩下各项自己的贡献。

$$
\mathbb E[a^2]=\sum_j\mathbb E[w_j^2]\mathbb E[x_j^2]
=d_{\rm in}s^2q.
$$

如果输入宽度 100、权重标准差 1，二阶矩会被放大到原来的 100 倍。再堆几层就可能很难稳定。为了保持近似线性层的前向尺度，可以让 $s^2\approx1/d_{\rm in}$。反向传播时，一个输入接收 $d_{\rm out}$ 个输出的梯度，相同近似会给出另一个要求 $s^2\approx1/d_{\rm out}$。

Xavier 初始化用输入输出宽度的平均数作折中，单位增益下取 $s^2=2/(d_{\rm in}+d_{\rm out})$。若使用对称均匀分布 $[-a,a]$，它的方差为 $a^2/3$，于是 $a=\sqrt{6/(d_{\rm in}+d_{\rm out})}$。注意别把均匀分布上界当成正态分布标准差。

对零点对称的加权和，ReLU 留下正半边，于是 $\mathbb E[\operatorname{ReLU}(a)^2]=\mathbb E[a^2]/2$。为了抵消这一半，He 初始化的前向版本取 $s^2=2/d_{\rm in}$。当两侧宽度都是 64，Xavier 标准差为 0.125，He 标准差约为 0.1768。这里跟踪的是二阶矩，ReLU 输出均值通常已经大于 0。

两颗隐藏神经元如果从入边、偏置到出边都对称，且更新完全相同，就可能永远学成同一个特征。随机初始化用来破坏对称性。它不能保证找到全局最优，也不能推出任何参数都不得初始化为零。[LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora) 可以让一侧全零、另一侧随机，首步仍有一条学习路径。

## 相同公式，统计组不同 {#groups}

记输入为 $X\in\mathbb R^{B\times T\times D}$，$B$ 个样本、每条 $T$ 个位置、每个位置 $D$ 个特征。先不考虑填充。把参与一次计算的坐标集合记为 $S$，每组有 $m$ 个值。对这些观测求均值和总体方差。

$$
\mu_S=\frac1m\sum_{i\in S}x_i,\qquad
v_S=\frac1m\sum_{i\in S}(x_i-\mu_S)^2.
$$

BatchNorm（BN）与 LayerNorm（LN）都可以把一个值先减组均值，再除以组标准差的稳定版本，最后加上可学习的逐特征缩放 $\gamma_d$ 和平移 $\beta_d$。

$$
y_i=\gamma_d\frac{x_i-\mu_S}{\sqrt{v_S+\epsilon}}+\beta_d.
$$

| 方法与约定 | 固定的轴 | 统计轴 | 统计量保留维度后的形状 |
|---|---|---|---|
| 训练态 BN，通道为 $D$ | 特征 $d$ | $B,T$ | $1\times1\times D$ |
| LN，`normalized_shape=D` | 样本 $b$、位置 $t$ | $D$ | $B\times T\times1$ |
| RMSNorm，末轴为 $D$ | 样本 $b$、位置 $t$ | $D$ 的平方平均 | $B\times T\times1$ |

这里的 LN 只指定末轴。若显式让库归一化最后两个轴，组当然会变大。BN 遇到二维输入 $[B,D]$ 时只沿批量轴统计。图像 $[B,C,H,W]$ 的常规 BN 则为每个通道收集 $B,H,W$ 上的值。

## 同一个 3，亲手算出三种结果 {#manual}

图里第一个词元为 $[1,3,5]$，我们看中间那个 3。先设 $\gamma=1,\beta=0$，为了手算暂略小正数 $\epsilon$。

**训练态 BN** 收集第二个特征在四个位置的数 $[3,0,7,2]$。均值为 3，方差为 $(0^2+(-3)^2+4^2+(-1)^2)/4=6.5$，所以输出为 0。现在只把第二个样本里的 7 换成 11，均值变成 4，方差变成 17.5，刚才那个 3 变为 $-1/\sqrt{17.5}\approx-0.239$。其他样本能影响它。

**LN** 在同一行用 $[1,3,5]$。均值也恰好为 3，方差为 $8/3$，中间坐标得到 0。刚才把另一个样本换掉对它没有影响。换看第一列的 1，它的 LN 结果是 $-2/\sqrt{8/3}\approx-1.225$。不能因为一个坐标相同就认定两种方法等价。

RMSNorm 使用均方根。它不减均值，通常只保留可学习的缩放。

$$
r=\sqrt{\frac1D\sum_{j=1}^D x_j^2+\epsilon},\qquad
\boxed{y_i=\gamma_i x_i/r}.
$$

同一行平方和为 $1+9+25=35$，中间那个 3 输出 $3/\sqrt{35/3}\approx0.878$。这里最容易混淆的是方差和均方。它们的关系是 $\mathbb E[x^2]=\operatorname{Var}(x)+(\mathbb E[x])^2$。如果把 RMS 的分母写成减均值后再平方，就少算了后一项。

用 $[3,3,3]$ 做反例尤其清楚。LN 居中后全部是 0，RMSNorm 输出接近 $[1,1,1]$。若分子保留 3，分母却误用了中心化方差，就会给出 $3/\sqrt\epsilon$ 这样的大数。

## 为什么 BN 区分训练和评估 {#eval}

训练时，BN 通常用当前小批的统计量做前向，并维护两份滚动统计。评估时若开启跟踪，就读已保存的统计量。这样同一个样本不会因为同批恰好放了别的测试样本就改变结果。PyTorch 中 BN 的动量参数 $\alpha$ 决定引入多少**新**统计量，与有些优化器里表示旧量比例的系数方向相反。

$$
\mu_{\rm run}'=(1-\alpha)\mu_{\rm run}+\alpha\mu_S,
$$
$$
v_{\rm run}'=(1-\alpha)v_{\rm run}+\alpha\frac{m}{m-1}v_S.
$$

注意这里的分母。PyTorch 这一约定下，训练前向用分母 $m$ 的方差，更新历史方差时用分母 $m-1$ 的估计。以刚才的 BN 组为例，若旧方差为 1、$\alpha=0.1$，新值为 $0.9+0.1(4/3)6.5\approx1.7667$。每通道仅有一个数时无法估计这份样本方差。批量为 1 并不自动意味着每通道只有一个数，还要看空间或时间长度。

因果语言建模要求当前位置只能用允许的上下文。若训练 BN 汇总整条时间轴，未来词元和填充位也会影响当前位置。注意力掩码挡住的是注意力路径，挡不住这里的统计路径。按位置做 LN 或 RMSNorm 正好避开这项耦合。LN 和 RMSNorm 通常训练与评估都用样本自身统计。

## 一个坐标的反传为什么影响同一行其他位置 {#backward}

以 RMSNorm 为例。设上游梯度 $g_i=\partial L/\partial y_i$，令 $a_i=g_i\gamma_i$。分母 $r$ 由整行决定，$\partial r/\partial x_k=x_k/(Dr)$。对 $x_i/r$ 求导时一条路径来自分子，一条来自公共分母。

$$
\frac{\partial L}{\partial x_k}
=\frac{a_k}{r}-\frac{x_k}{Dr^3}\sum_i a_i x_i.
$$

即使只有第一个输出有上游梯度，其余坐标也可能通过分母收到信号。若 $x=(3,4)$、$a=(1,0)$，忽略 $\epsilon$，第二个坐标的梯度为 $-12/(2(\sqrt{12.5})^3)\approx-0.136$。要靠这个例子检查有没有把分母错误地从计算图中断开。

## 读代码时盯住轴和状态 {#code}

<!-- code:norm -->

前向用的均值、方差不能 `detach`，历史统计只做跨批记录，所以更新时会分离。若换成 `nn.BatchNorm1d(D)`，它对三维输入期望 $[B,D,T]$，需要先把 $[B,T,D]$ 的后两轴交换，处理后再换回来。拿 $T=D$ 的测试数据很难及时发现错轴，练习特意使用 $2\times3\times4$。

## 自己设计能区分三者的输入 {#practice}

先给某一行每个坐标加同一个常数。LN 居中后不变，RMSNorm 通常会变。再只改另一条样本，预测训练态 BN 和 LN 谁会动。最后把这一行整体乘一个正数，考虑 $\epsilon$ 何时让缩放不变性只近似成立。

<!-- widget:questions -->

网页手写单行 RMSNorm。再用 `python -m labs.check norm` 对照 `labs/unit/norm.py` 的前向、输入梯度、历史更新和初始化尺度。下一节会把模式切换、损失与更新组装成一次完整训练。

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [Glorot 与 Bengio](https://proceedings.mlr.press/v9/glorot10a.html) 和 [He 等，§2.2](https://arxiv.org/pdf/1502.01852) 用于比较前后向尺度与整流单元下的二阶矩。
- [Batch Normalization](https://arxiv.org/pdf/1502.03167)、[Layer Normalization](https://arxiv.org/pdf/1607.06450)、[RMSNorm](https://arxiv.org/pdf/1910.07467) 是三种统计规则的原始出处。
- [PyTorch BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) 用于核对输入轴、前向与滚动方差。[LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) 和 [RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) 用于核对末轴和稳定项。

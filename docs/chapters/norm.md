# 2.5　初始化、BatchNorm、LayerNorm 与 RMSNorm

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-norm)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#norm)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#norm/ide)

建议先读　[2.2 反向传播与计算图](bp.md)

<details>
<summary>本节目录</summary>

- [01　为什么初始权重也要考虑输入宽度](#init)
- [02　相同公式，统计组不同](#groups)
- [03　同一个 3，亲手算出三种结果](#manual)
- [04　为什么 BN 区分训练和评估](#eval)
- [05　一个坐标的反传为什么影响同一行其他位置](#backward)
- [06　读代码时盯住轴和状态](#code)
- [07　自己设计能区分三者的输入](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

同一个词，换一批和它一起训练的句子，归一化后的结果会变吗？先看网络变深后，为什么需要控制数值的大小。再拿两句话、每句两个词做例子，算一遍哪些方法会让别的句子影响这个词。

<a name="init"></a>

## 为什么初始权重也要考虑输入宽度

平方的平均 $`\mathbb E[z^2]=\mathrm{Var}(z)+(\mathbb E z)^2`$。展开加权和的平方时，若权重独立、零均值且独立于输入，不同权重的交叉项期望为零，只剩各项平方的和。

每层都把许多带权重的输入相加。输入越多，和的波动会不会也变大？先看刚初始化、还没有训练过的网络。一个神经元有 $`d_{\rm in}`$ 个输入。输入是随机变量 $`x_j`$，权重为 $`w_j`$，先假设二者独立，权重之间也独立且均值为 0，暂时忽略偏置。每个输入的二阶矩为 $`q=\mathbb E[x_j^2]`$，每个权重的方差为 $`s^2`$。单个神经元的加权和为 $`a=\sum_j w_jx_j`$。

展开平方，交叉项含独立零均值权重的乘积，其期望为零，剩下各项自己的贡献。

```math
\mathbb E[a^2]=\sum_j\mathbb E[w_j^2]\mathbb E[x_j^2]
=d_{\rm in}s^2q.
```

如果输入宽度 100、权重标准差 1，二阶矩会被放大到原来的 100 倍。再堆几层就可能很难稳定。为了保持近似线性层的前向尺度，可以让 $`s^2\approx1/d_{\rm in}`$。反向传播时，一个输入接收 $`d_{\rm out}`$ 个输出的梯度，相同近似会给出另一个要求 $`s^2\approx1/d_{\rm out}`$。

反传给输入 j 的量是 $`\sum_k g_k W_{jk}`$。按独立近似，平方平均随输出项数累积，故反向看输出宽度，前向看输入宽度。

Xavier 初始化用输入输出宽度的平均数作折中，单位增益下取 $`s^2=2/(d_{\rm in}+d_{\rm out})`$。若使用对称均匀分布 $`[-a,a]`$，它的方差为 $`a^2/3`$，于是 $`a=\sqrt{6/(d_{\rm in}+d_{\rm out})}`$。注意别把均匀分布上界当成正态分布标准差。

用平均宽度 $`(d_{in}+d_{out})/2`$ 替代单边宽度，取倒数就得到 $`2/(d_{in}+d_{out})`$，这是方差，抽样用的标准差还要开方。

对零点对称的加权和，ReLU 留下正半边，于是 $`\mathbb E[{\mathrm{ReLU}}(a)^2]=\mathbb E[a^2]/2`$。为了抵消这一半，He 初始化的前向版本取 $`s^2=2/d_{\rm in}`$。当两侧宽度都是 64，Xavier 标准差为 0.125，He 标准差约为 0.1768。这里跟踪的是二阶矩，ReLU 输出均值通常已经大于 0。

ReLU 把负的一半压到零。对称分布的正负两半贡献相同的平方和，故二阶矩减半。输出均值通常已非零，不能说方差也恰好减半。

两颗隐藏神经元如果从入边、偏置到出边都对称，且更新完全相同，就可能永远学成同一个特征。随机初始化用来破坏对称性。它不能保证找到全局最优，也不能推出任何参数都不得初始化为零。[LoRA](lora.md) 可以让一侧全零、另一侧随机，首步仍有一条学习路径。

<a name="groups"></a>

## 相同公式，统计组不同

记输入为 $`X\in\mathbb R^{B\times T\times D}`$，$`B`$ 个样本、每条 $`T`$ 个位置、每个位置 $`D`$ 个特征。先不考虑填充。把参与一次计算的坐标集合记为 $`S`$，每组有 $`m`$ 个值。对这些观测求均值和总体方差。

$`i=(b,t,d)`$ 表示第 b 个样本、第 t 个位置、第 d 个通道。若缩放和平移参数只带 d，下一个位置仍用同一对参数。统计量的共享范围要另看归约轴。

```math
\mu_S=\frac1m\sum_{i\in S}x_i,\qquad
v_S=\frac1m\sum_{i\in S}(x_i-\mu_S)^2.
```

BatchNorm（BN）与 LayerNorm（LN）都可以把一个值先减组均值，再除以组标准差的稳定版本，最后加上可学习的逐特征缩放 $`\gamma_d`$ 和平移 $`\beta_d`$。

```math
y_i=\gamma_d\frac{x_i-\mu_S}{\sqrt{v_S+\epsilon}}+\beta_d.
```

| 方法与约定 | 固定的轴 | 统计轴 | 统计量保留维度后的形状 |
|---|---|---|---|
| 训练态 BN，通道为 $`D`$ | 特征 $`d`$ | $`B,T`$ | $`1\times1\times D`$ |
| LN，`normalized_shape=D` | 样本 $`b`$、位置 $`t`$ | $`D`$ | $`B\times T\times1`$ |
| RMSNorm，末轴为 $`D`$ | 样本 $`b`$、位置 $`t`$ | $`D`$ 的平方平均 | $`B\times T\times1`$ |

这里的 LN 只指定末轴。若显式让库归一化最后两个轴，组当然会变大。BN 遇到二维输入 $`[B,D]`$ 时只沿批量轴统计。图像 $`[B,C,H,W]`$ 的常规 BN 则为每个通道收集 $`B,H,W`$ 上的值。

把 $`B=2,T=2,D=3`$ 展开成两张小表。每张表是一句话，行 t1、t2 是两个词的位置，列 d1、d2、d3 是三个特征。现在只看第一句话、第一行、第二列的 3。训练时的 BN 固定列，收集两张表里这一列的四个数。LN 和 RMSNorm 固定一句话中的一个位置，只看它所在的那一行。

切换方法时先别换选中的数。记下高亮的格子，再看右下角的结果。

<!-- book:widget:norm -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/norm-1.png">
  <img src="../images/figures/norm-1.png" width="100%" alt="图 2.5-1　批归一化选取的统计范围">
</picture>

**图 2.5-1　批归一化选取的统计范围。** 选中样本 1 的 t1、d2，训练态 BN 取 [3, 0, 7, 2]，LN 取 [1, 3, 5]。两组均值碰巧都是 3，两个输出都为 0。改选左边的 1 就能看出差异。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#norm/groups)
<!-- /book -->

<a name="manual"></a>

## 同一个 3，亲手算出三种结果

第一句话的第一个位置有三个特征 $`[1,3,5]`$，我们看中间的 3。两句话的第二列分别是 $`[3,0]`$ 和 $`[7,2]`$。先设 $`\gamma=1,\beta=0`$，为了手算暂略小正数 $`\epsilon`$。

**训练态 BN** 收集第二个特征在四个位置的数 $`[3,0,7,2]`$。均值为 3，方差为 $`(0^2+(-3)^2+4^2+(-1)^2)/4=6.5`$，所以输出为 0。做个纸上实验，只把第二个样本里的 7 换成 11，均值变成 4，方差变成 17.5，刚才那个 3 变为 $`-1/\sqrt{17.5}\approx-0.239`$。其他样本能影响它。

**LN** 在同一行用 $`[1,3,5]`$。均值也恰好为 3，方差为 $`8/3`$，中间坐标得到 0。刚才把另一个样本换掉对它没有影响。换看第一列的 1，它的 LN 结果是 $`-2/\sqrt{8/3}\approx-1.225`$。不能因为一个坐标相同就认定两种方法等价。

RMSNorm 使用均方根。它不减均值，通常只保留可学习的缩放。

```math
r=\sqrt{\frac1D\sum_{j=1}^D x_j^2+\epsilon},\qquad
\boxed{y_i=\gamma_i x_i/r}.
```

同一行平方和为 $`1+9+25=35`$，中间那个 3 输出 $`3/\sqrt{35/3}\approx0.878`$。这里最容易混淆的是方差和均方。它们的关系是 $`\mathbb E[x^2]={\mathrm{Var}}(x)+(\mathbb E[x])^2`$。如果把 RMS 的分母写成减均值后再平方，就少算了后一项。

用 $`(2,2)`$ 试算。减均值后两个分量都为零，只除均方根则约为 $`(1,1)`$。RMSNorm 保留共同偏移，少算一次均值，是否合适取决于模型。

用 $`[3,3,3]`$ 做反例尤其清楚。LN 居中后全部是 0，RMSNorm 输出接近 $`[1,1,1]`$。若分子保留 3，分母却误用了中心化方差，就会给出 $`3/\sqrt\epsilon`$ 这样的大数。

<a name="eval"></a>

## 为什么 BN 区分训练和评估

训练时，BN 通常用当前小批的统计量做前向，并维护两份滚动统计。评估时若开启跟踪，就读已保存的统计量。这样同一个样本不会因为同批恰好放了别的测试样本就改变结果。PyTorch 中 BN 的动量参数 $`\alpha`$ 决定引入多少**新**统计量，与有些优化器里表示旧量比例的系数方向相反。

```math
\mu_{\rm run}'=(1-\alpha)\mu_{\rm run}+\alpha\mu_S,
```
```math
v_{\rm run}'=(1-\alpha)v_{\rm run}+\alpha\frac{m}{m-1}v_S.
```

注意这里的分母。PyTorch 这一约定下，训练前向用分母 $`m`$ 的方差，更新历史方差时用分母 $`m-1`$ 的估计。以刚才的 BN 组为例，若旧方差为 1、$`\alpha=0.1`$，新值为 $`0.9+0.1(4/3)6.5\approx1.7667`$。每通道仅有一个数时无法估计这份样本方差。批量为 1 并不自动意味着每通道只有一个数，还要看空间或时间长度。

$`\frac{m}{m-1}\frac1m\sum_i(x_i-\bar x)^2=\frac1{m-1}\sum_i(x_i-\bar x)^2`$。训练时当前批归一化用前一种分母 m，更新运行方差时用修正值，要求 m 大于 1。

因果语言建模要求当前位置只能用允许的上下文。若训练 BN 汇总整条时间轴，未来词元和填充位也会影响当前位置。注意力掩码挡住的是注意力路径，挡不住这里的统计路径。按位置做 LN 或 RMSNorm 正好避开这项耦合。LN 和 RMSNorm 通常训练与评估都用样本自身统计。

预测下一个词时，跨时间统计可能把未来词带进当前结果。短句补齐的零还会拉低均值。仅在当前位置沿特征轴归一化可避开这两条路径。

<a name="backward"></a>

## 一个坐标的反传为什么影响同一行其他位置

以 RMSNorm 为例。设上游梯度 $`g_i=\partial L/\partial y_i`$，令 $`a_i=g_i\gamma_i`$。分母 $`r`$ 由整行决定，$`\partial r/\partial x_k=x_k/(Dr)`$。对 $`x_i/r`$ 求导时一条路径来自分子，一条来自公共分母。

```math
\frac{\partial L}{\partial x_k}
=\frac{a_k}{r}-\frac{x_k}{Dr^3}\sum_i a_i x_i.
```

即使只有第一个输出有上游梯度，其余坐标也可能通过分母收到信号。若 $`x=(3,4)`$、$`a=(1,0)`$，忽略 $`\epsilon`$，第二个坐标的梯度为 $`-12/(2(\sqrt{12.5})^3)\approx-0.136`$。要靠这个例子检查有没有把分母错误地从计算图中断开。

令 $`u=\sum_j x_j^2/D+\epsilon,r=u^{-1/2}`$，则 $`\partial r/\partial x_i=-r^3x_i/D`$。设缩放后的上游量为 $`a_j=g_j\gamma_j`$，对 $`\sum_j a_j x_j r`$ 分别求直接路径与公共分母路径，得 $`a_i r-x_i r^3\sum_j a_jx_j/D`$。

<a name="code"></a>

## 读代码时盯住轴和状态

<!-- book:code:norm -->
<a name="code-norm"></a>

[查看源文件 `norm.py`](../../labs/solutions/norm.py)

```python
"""2.5 统一使用 [B,T,D]。各特征的缩放和偏置均为 [D]。"""
import math
import torch


def batch_train(x, gain, bias, running_mean, running_var, momentum, eps):
    """BN 训练步，无填充。前向用总体方差，更新历史用样本方差。返回输出和新的两份历史值。"""
    n = x.shape[0]*x.shape[1]
    if n < 2:
        raise ValueError("每个通道至少两个观测")
    mean = x.mean((0,1))
    var = (x-mean).square().mean((0,1))
    y = gain*(x-mean)/torch.sqrt(var+eps)+bias
    new_m = (1-momentum)*running_mean + momentum*mean.detach()
    new_v = (1-momentum)*running_var + momentum*var.detach()*n/(n-1)
    return y,new_m,new_v


def layer(x, gain, bias, eps):
    """逐位置 LayerNorm。只沿最后一轴求总体方差。"""
    a = x - x.mean(-1,keepdim=True)
    return gain*a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)+bias


def rms(x, gain, eps):
    """逐位置 RMSNorm，无偏置。"""
    return gain*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)


def stds(d_in,d_out):
    """给定正的输入与输出宽度。返回 Xavier 正态与 ReLU 下 He 正态的推荐标准差。"""
    return math.sqrt(2/(d_in+d_out)), math.sqrt(2/d_in)
```

**预期输出 · 仅定义，不打印**

一个位置的两个特征为 [1,3]，缩放均为 1，偏置为 0。取很小的正数防止除零时，layer 返回的这两个值接近 [−1,1]。
<!-- /book -->

前向用的均值、方差不能 `detach`，历史统计只做跨批记录，所以更新时会分离。若换成 `nn.BatchNorm1d(D)`，它对三维输入期望 $`[B,D,T]`$，需要先把 $`[B,T,D]`$ 的后两轴交换，处理后再换回来。拿 $`T=D`$ 的测试数据很难及时发现错轴，练习特意使用 $`2\times3\times4`$。

对 `[B,T,D]` 用 `mean((0,1))` 同时消掉批次和位置，剩 `[D]`。用 `mean(-1,keepdim=True)` 只压缩特征轴，得到 `[B,T,1]`，每个位置有自己的数。

`torch.rsqrt(z)` 就是 `1 / torch.sqrt(z)`。先在平方均值上加一个小正数，再求倒数平方根，避免全零行除以零。

`BatchNorm1d` 的 1 指一个序列轴。三维输入要求 `[B,D,T]`，先从 `[B,T,D]` 交换后两轴，算完再交换回来。

<a name="practice"></a>

## 自己设计能区分三者的输入

先给某一行每个坐标加同一个常数。LN 居中后不变，RMSNorm 通常会变。再只改另一条样本，预测训练态 BN 和 LN 谁会动。最后把这一行整体乘一个正数，考虑 $`\epsilon`$ 何时让缩放不变性只近似成立。

乘正数 c 后分母变为 $`\sqrt{c^2v+\epsilon}`$。提出 c，根号内还剩 $`\epsilon/c^2`$，因此只有忽略小量时才完全抵消。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 输入 [2,3,4] 是批量、时间、特征。训练态 BN 每个特征收集几个数？**

- A. 4
- B. 6
- C. 12

<details>
<summary>核对答案与理由</summary>

**B**　固定最后一个特征，汇总 2 个样本各自的 3 个位置。

</details>

**2. 取单位缩放、零偏置、很小的 ε。对 [3,3,3] 做 RMSNorm 的结果接近什么？**

- A. [0,0,0]
- B. [3,3,3]
- C. [1,1,1]

<details>
<summary>核对答案与理由</summary>

**C**　均方是 9，均方根约为 3，各项约为 1。只有中心化才会把这一行全变成零。

</details>

**3. 归一化时把分母从计算图分离，哪个检查最能发现问题？**

- A. 比较输入梯度
- B. 只比较前向值
- C. 只比较形状

<details>
<summary>核对答案与理由</summary>

**A**　切断梯度不会改变当前数值，却丢掉所有输入通过分母影响输出的路径。

</details>
<!-- /book -->

网页手写单行 RMSNorm。再用 `python -m labs.check norm` 对照 `labs/unit/norm.py` 的前向、输入梯度、历史更新和初始化尺度。下一节会把模式切换、损失与更新组装成一次完整训练。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-norm"></a>

#### 实现 RMSNorm

输入一个词元的特征列表 x 和逐特征增益 gain。均方加 1e-6 后开方，返回缩放后的特征列表。不要减均值。

- x · 一个位置的特征列表
- gain · 同形逐特征权重

一个归一化且乘过增益的列表。

```python
import math

def solve(x, gain):
    # 先求平方的平均，不能先求平均再平方。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#norm/ide/norm)

**正值、非零均值**

输入　`[[3,4],[1,1]]`

输出　`[0.848528104,1.131370805]`

先求平方的平均，不能先求平均再平方。

<details>
<summary>逐步提示</summary>

1. 先求平方的平均，不能先求平均再平方。
2. 均方加 1e-6 再开根，最后逐坐标乘上增益。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**正值、非零均值**

```json
{"input":[[3,4],[1,1]],"expected":[0.848528104,1.131370805]}
```

先求平方的平均，不能先求平均再平方。

**全零输入**

```json
{"input":[[0,0],[1,2]],"expected":[0,0]}
```

均方加 1e-6 再开根，最后逐坐标乘上增益。

**不同增益**

```json
{"input":[[-1,1,1],[1,2,3]],"expected":[-0.9999995,1.999999,2.9999985]}
```

均方加 1e-6 再开根，最后逐坐标乘上增益。

**极小输入检验 epsilon**

```json
{"input":[[0.001],[1]],"expected":[0.707106781]}
```

确认平滑项加在根号内。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(x, gain):
    rms = math.sqrt(sum(v*v for v in x)/len(x)+1e-6)
    return [v*g/rms for v,g in zip(x,gain)]
```

</details>

**完整手写任务**　补全 [labs/unit/norm.py](../../labs/unit/norm.py)，从 仓库或练习包根目录运行 `python -m labs.check norm`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Glorot 与 Bengio](https://proceedings.mlr.press/v9/glorot10a.html) 和 [He 等，§2.2](https://arxiv.org/pdf/1502.01852) 用于比较前后向尺度与整流单元下的二阶矩。
- [Batch Normalization](https://arxiv.org/pdf/1502.03167)、[Layer Normalization](https://arxiv.org/pdf/1607.06450)、[RMSNorm](https://arxiv.org/pdf/1910.07467) 是三种统计规则的原始出处。
- [PyTorch BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) 用于核对输入轴、前向与滚动方差。[LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) 和 [RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) 用于核对末轴和稳定项。

<!-- book:footer -->
---

← 上一节 [2.4 调度、裁剪与正则化](schedule.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.6 完整训练循环](mlp.md) →
<!-- /book -->

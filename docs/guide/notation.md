# 符号、维度与常用运算

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[从第一节开始](../chapters/axes.md)　·　[打开互动版](https://iur33.github.io/dl-posttraining-handbook/#notation)　·　[练习包说明](../../labs/README.md)

<details>
<summary>本页目录</summary>

- [01　全书的记号](#letters)
- [02　转置、矩阵乘和逐项乘](#multiply)
- [03　从批量到多头](#heads)
- [04　概率与梯度的读法](#probability)
- [05　数量与单位](#units)

</details>
<!-- /book -->

遇到一行不熟的公式，先选一个具体坐标，问它引用了哪些数。再把共同运算写成矩阵，检查哪些轴保留、哪些轴被加总。这个习惯从线性层贯穿到策略梯度。

<a name="letters"></a>

## 全书的记号

| 符号 | 常见含义 | 需要留意的复用 |
|---|---|---|
| $`x,X`$ | 单个向量、一批张量 | 一维张量没有独立行列方向 |
| $`i,j,k`$ | 位置、坐标或类别的下标 | 代码从 0 起，数学求和常从 1 起 |
| $`B,N`$ | 批大小、样本数或展开后的行数 | LoRA 的 $`B`$ 是升维因子 |
| $`T,D`$ | 时间或词元长度、模型特征宽度 | 采样与蒸馏的 $`T`$ 也表示温度 |
| $`H,d_k,d_v`$ | 头数、单头键宽、值宽 | 循环网络用 $`H`$ 表示隐藏状态或其宽度 |
| $`C,V`$ | 类别数、词表大小 | 注意力的 $`V`$ 是值张量，强化学习的 $`V(s)`$ 是状态价值 |
| $`r,\alpha`$ | 低秩宽度、缩放系数 | 强化学习里 $`r`$ 常为奖励，依章节重新定义 |
| $`\theta,\pi_\theta`$ | 参数集合、给定状态的动作概率分布 | 语言模型里动作往往是下一个词元 |
| $`s_t,a_t,R_{t+1}`$ | 状态、动作、该动作之后的即时奖励 | 时间下标按状态先于动作结果写 |
| $`\gamma,\lambda`$ | 折扣因子、GAE 中的衰减因子 | 正则项的 $`\lambda`$ 含义不同 |

首字母相同不代表含义相同。看到 $`B`$ 先看它是否出现在形状里，还是正在乘另一个矩阵。遇到同一章里的局部算例，优先使用该例紧邻公式给出的定义。

<a name="multiply"></a>

## 转置、矩阵乘和逐项乘

左矩阵有两行，每行三个特征。右矩阵有三行、两列。第一行与第一列配对，得 $`2\times1+1\times0+1\times(-1)=1`$。第二行只选中右矩阵的第二行。

```math
\begin{bmatrix}2&1&1\\0&1&0\end{bmatrix}
\begin{bmatrix}1&0\\0&2\\-1&1\end{bmatrix}
=\begin{bmatrix}1&3\\0&2\end{bmatrix}.
```

| 数学 | PyTorch | 哪些轴变了 |
|---|---|---|
| $`XW`$ | `x @ w` | 左末轴与右倒数第二轴相同，沿它求和 |
| $`A^\top`$ | `a.transpose(-2,-1)` | 只交换后两轴 |
| $`X\odot Y`$ | `x * y` | 逐项乘，先检查广播 |
| $`\sum_j X_{ij}`$ | `x.sum(-1,keepdim=True)` | 沿每行最后一轴求和，保留长度 1 |
| $`\mathbf1[\cdot]`$ | `x > 0` 等比较 | 产生布尔指示量 |
| $`{\mathrm{diag}}(x)`$ | `torch.diag(x)` | 一维输入变成对角矩阵 |
| $`\Vert x\Vert_2`$ | `x.square().sum().sqrt()` | 这里把所有元素合成一个长度 |

对 $`X\in\mathbb R^{N\times D}`$，第 1 章的数学右乘权重为 $`W\in\mathbb R^{D\times K}`$。PyTorch 线性层把它存为 $`A=W^\top\in\mathbb R^{K\times D}`$。所以 $`Y=XW=XA^\top`$。若 $`G=\nabla_YL`$，数学权重的梯度是 $`X^\top G`$，库存储权重的梯度为 $`G^\top X`$。看两个版本的 [矩阵例子](../chapters/axes.md) 和 [低秩分解](../chapters/lora.md#factor) 时，可以在纸上把这两行并排放置。

<a name="heads"></a>

## 从批量到多头

让 $`B=2,T=5,D=12,H=3`$。每个词元有 12 个特征，拆成三头，每头 4 个。拆头和换轴合起来才把同一头在各位置上的向量放到一起。

```math
[2,5,12]\to[2,5,3,4]\to[2,3,5,4].
```

同一头内 $`QK^\top`$ 的后两轴从 $`(5,4)(4,5)`$ 得到 $`(5,5)`$，每行代表一个查询，每列代表一个键。在最后一轴做 Softmax。再乘 $`[2,3,5,4]`$ 的值张量，输出恢复到每头 4 个坐标。换回位置轴再拼接。遇到缓存时，查询条数和键条数可能不同，详见 [5.4](../chapters/cache.md)。

<a name="probability"></a>

## 概率与梯度的读法

$`P(Y=i\mid x)`$ 读作给定输入 $`x`$ 后随机类别 $`Y`$ 取 $`i`$ 的概率。对连续值，$`f(y\mid x)`$ 若表示密度，要在区间上积分才得到概率。固定观测后比较候选参数，得到似然。$`\mathbb E_{X\sim P}[g(X)]`$ 表示按 $`P`$ 给函数值加权，离散时就是 $`\sum_x p(x)g(x)`$。全书默认使用自然对数，$`\log`$ 与 $`\ln`$ 同义。

对标量损失 $`L`$，$`\nabla_XL`$ 与 $`X`$ 同形，第 $`(i,j)`$ 项就是 $`\partial L/\partial X_{ij}`$。对向量输出 $`f:\mathbb R^n\to\mathbb R^m`$，雅可比 $`J`$ 是 $`m\times n`$ 的矩阵，第 $`i`$ 行对应输出 $`i`$。反向传播常用 $`J^\top v`$ 直接把上游列梯度传回输入。`detach()` 会保留当前数值并切断该条求导路径，它不会自动复制底层存储。

强化学习里 $`G_t`$ 常指从某一步开始的折扣回报。$`\hat A_t`$ 是动作相对基线好坏的估计，正负影响更新方向。$`\pi_{\rm old}`$ 表示生成这批轨迹的策略快照，$`\pi_{\rm ref}`$ 常是用于约束偏移的参考策略。两者即使在起点拥有相同权重，也承担不同任务。

<a name="units"></a>

## 数量与单位

参数量的 M、B 分别表示 $`10^6,10^9`$。一字节是 8 位。显存的 GB 按 $`10^9`$ 字节，GiB 按 $`2^{30}`$ 字节。一个 7B 模型只存两字节的权重，约需 14 GB 或 13.04 GiB，尚未包括梯度、激活和优化器状态。单位和统计范围都要写清，见 [6.5](../chapters/memory.md)。

若一次正确率从 80% 变为 84%，绝对提高 4 个百分点，相对提高 $`4/80=5\%`$。[9.3](../chapters/alignment.md) 使用同题配对统计，对比前后有多少题从错变对，又有多少题从对变错。

<!-- book:footer -->
---

[全书目录](../../README.md#contents)　·　[学习指南](index.md)　·　[环境与练习](setup.md)　·　[1.1 矩阵、转置与广播](../chapters/axes.md) →　·　[下载离线版](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/handbook-offline.html)　·　[提交反馈](https://github.com/iur33/dl-posttraining-handbook/issues/new?template=reading.yml)
<!-- /book -->

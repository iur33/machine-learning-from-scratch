# 4.1　Self-Attention 自注意力

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 4 章　构建 Transformer](../../README.md#chapter-4)　·　[代码](#code-attention)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#attention)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#attention/ide)

建议先读　[1.1 矩阵、转置与广播](axes.md)　·　[1.3 Softmax 与交叉熵](softmax.md)

<details>
<summary>本节目录</summary>

- [01　一句话里的三种角色](#qkv)
- [02　从向量到矩阵](#shapes)
- [03　从分数到权重](#softmax)
- [04　两个词的完整手算](#numbers)
- [05　因果掩码与热力图](#mask)
- [06　梯度如何流回 Q、K、V](#backward)
- [07　用 PyTorch 写一个注意力头](#torch)
- [08　排查与手写练习](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

“小猫钻进纸箱，它睡着了。”读到“它”时，怎样把“小猫”的信息带过来？我们先看一个词怎样读取上下文，再把同一件事写成矩阵乘法，最后亲手实现一个注意力头。

<a name="qkv"></a>

## 一句话里的三种角色

内积把同维乘积加起来。同号且幅度大的分量会推高分数，异号会抵消。这里投影省略偏置以便手算，和代码的 `bias=False` 一致。内积大小也受向量长度影响。

假如每个词只能看到自己的初始向量，两个句子里的“它”就很难区分。“小猫钻进纸箱，它睡着了”和“小猫钻进纸箱，它塌了”需要依靠不同线索。下面只截取共同的前四个词块“小猫、钻进、纸箱、它”。读到这里，后半句还没出现，不能要求模型提前知道答案。图中的数字是教学设定，用来观察信息如何汇合。

把前三个词写在三张卡片上。现在单独拿来一句问题“谁会睡觉”，用这句话去匹配卡片的索引词，然后读取匹配到的内容。问题来自外部，这是一次使用**外部查询**的注意力计算。如果每张卡片也能根据自己的内容提出问题，所有卡片都从同一组卡片取信息，就得到了自注意力。

### 为什么一个词要变成三个向量？

同一个“小猫”，在三个步骤里承担的工作不同。把它的输入向量记为行向量 $`x_i`$，下标 $`i`$ 表示第几个位置。

| 名称 | 它回答的问题 | 在哪一步使用 |
|---|---|---|
| 查询 Query，$`q_i`$ | 当前位置想找什么？ | 和每一个候选键做内积 |
| 键 Key，$`k_j`$ | 第 $`j`$ 个位置能匹配什么？ | 给各个查询提供匹配依据 |
| 值 Value，$`v_j`$ | 读到第 $`j`$ 个位置会取走什么内容？ | 在输出中按权重相加 |

查询与键需要能比较，内容却可以有另一套维度。比如用两项特征决定相关程度，用三项特征描述内容。所以查询和键的宽度必须一致，值的宽度可以单独选择。

这里的三个角色都通过可学习的线性变换产生。整个句子共用同一套查询权重，也共用同一套键权重和值权重。三个角色各有自己的参数，输入来自同一条序列，这就是 Self 的含义。

```math
q_i=x_iW_Q,\qquad k_i=x_iW_K,\qquad v_i=x_iW_V
```

> 先猜一下。如果所有候选词提供的值向量完全相同，改变查询还能改变最后的加权平均吗？后面用两个词的完整手算检验这个猜想。

现在把“它”当作提问的词。底下四个词都提供键和值，包括“它”自己。先把四条线的粗细看成分配比例。假设“小猫”的值向量有一个坐标是 10，另外三个词的这个坐标全为 0。如果“小猫”分到约 68%，那么“它”读回的这个坐标就是约 $`0.68\times10=6.8`$。

<!-- book:widget:flow -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/attention-1.png">
  <img src="../images/figures/attention-1.png" width="100%" alt="图 4.1-1　“它”从四个词读取信息的权重">
</picture>

**图 4.1-1　“它”从四个词读取信息的权重。** 上方的“它”发出查询，下方四个词提供内容。连到“小猫”的线最粗，权重约 67.9%。这些向量是为手算设定的，权重不代表指代判断正确的概率。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#attention/qkv)
<!-- /book -->

图里的 67.9% 从哪里来？下一步先算“它”和“小猫”的匹配分数，再让这个分数和另外三个分数竞争。后面两张图都能沿着第 4 行、第 1 列找回这条线。

<a name="shapes"></a>

## 从向量到矩阵

先记住每行权重如何使用。$`O_{ib}=\sum_jP_{ij}V_{jb}`$，也就是查询 i 按候选 j 的权重混合第 b 个值特征。下一步才解释这些权重如何得到。

先只看一个句子，忽略批量。$`T`$ 是词元个数，词元指分词后模型处理的基本单位。每个词元有 $`D`$ 个输入特征，把它们一行一个地排成矩阵 $`X`$。令 $`d_k`$ 为查询和键的宽度，$`d_v`$ 为值的宽度。沿用那四个词块，按“小猫、钻进、纸箱、它”排列，取 $`T=4`$。设每个词有 5 个输入特征，生成的查询和键各有 2 个数，值有 3 个数。

| 量 | 数学形状 | 本例 | 一行的含义 |
|---|---|---|---|
| $`X`$ | $`T\times D`$ | $`4\times5`$ | 一个词元的输入 |
| $`W_Q,W_K`$ | $`D\times d_k`$ | $`5\times2`$ | 一个输入特征对查询或键的系数 |
| $`Q,K`$ | $`T\times d_k`$ | $`4\times2`$ | 一个查询或一个键 |
| $`W_V`$ | $`D\times d_v`$ | $`5\times3`$ | 一个输入特征对值的贡献系数 |
| $`V`$ | $`T\times d_v`$ | $`4\times3`$ | 一个候选位置的内容 |
| $`S,P`$ | $`T\times T`$ | $`4\times4`$ | 一个查询对所有键的分数或权重 |
| $`O`$ | $`T\times d_v`$ | $`4\times3`$ | 这个位置读回的向量 |

### 第一步，生成三张表

$`x_iW_Q`$ 可以逐行计算。把所有行叠起来，同样的计算只需一次矩阵乘法。矩阵相乘时，左边的列数必须等于右边的行数。这里被求和的正是输入的 5 个特征。计算后，仍然有四个词，每个词用两个数来提问。

```math
\underbrace{X}_{4\times5}\underbrace{W_Q}_{5\times2}
=\underbrace{Q}_{4\times2}
```

```math
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
```

### 第二步，为什么要转置 K？

第 $`i`$ 个查询和第 $`j`$ 个键都是行向量。取“它”的查询 $`q_4=[2,0.2]`$ 和“小猫”的键 $`k_1=[2,0]`$。两个向量的对应坐标相乘，得到 4 和 0，相加得到内积 $`2\times2+0.2\times0=4`$。把键变成一列，行乘列恰好做了这件事。

```math
q_i k_j^\top=\sum_{a=1}^{d_k}Q_{ia}K_{ja}
```

$`K^\top`$ 的第 $`j`$ 列刚好是 $`k_j^\top`$。一次矩阵乘法就能得到所有位置之间的分数。下图左边从上往下读查询，中间从左往右读键，顺序都是小猫、钻进、纸箱、它。找到结果的左下角，先确认它对应第 4 行和第 1 列。

<!-- book:widget:matrix -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/attention-2.png">
  <img src="../images/figures/attention-2.png" width="100%" alt="图 4.1-2　“它”匹配“小猫”的原始点积">
</picture>

**图 4.1-2　“它”匹配“小猫”的原始点积。** 第 4 行是“它”的查询，第 1 列是“小猫”的键。左下角的 4 是两项乘积的和。先除以 √2，再和这一行的另外三项一起做 Softmax，才会得到 67.9%。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#attention/shapes)
<!-- /book -->

检查结果时，先说清**两条保留下来的轴各代表什么**。第一条是发出查询的位置，第二条是提供键的位置。$`Q^\top K`$ 也能乘，但会得到 $`2\times2`$ 的特征关系，回答不了“第 4 个词应该读第 1 个词多少”这个问题。

### 为什么有的教材写成 KᵀQ？

有些教材把词元按列放。设 $`X_c=X^\top`$，于是 $`X_c`$ 的形状为 $`5\times4`$。由乘积转置规则，$`Q_c=Q^\top=W_Q^\top X_c`$，形状为 $`2\times4`$。此时一个查询占一列，要在每列内部对所有键做归一化。

```math
K_c^\top Q_c=K Q^\top=(QK^\top)^\top
```

令按列归一化得到的权重为 $`P_c`$，那么 $`P_c=P^\top`$。列向量约定下的输出为 $`V_cP_c`$，转回行向量后，$`(V_cP_c)^\top=P V`$。分数、归一化轴、聚合顺序要一起变。只把 $`Q`$ 和 $`K`$ 互换，通常会得到另一种计算。

<a name="softmax"></a>

## 从分数到权重

### 为什么除以键宽的平方根？

把一个查询和一个键的第 $`a`$ 个分量分别记作 $`q_a,k_a`$。先做一个分析尺度的假设。它们互相独立，均值均为零，方差均为 1。期望 $`\mathbb E`$ 表示按概率取平均，方差 $`{\mathrm{Var}}`$ 描述与均值的偏离程度。

用 $`\mathrm{Var}(X)=\mathbb E[X^2]-(\mathbb E X)^2`$。若 q、k 独立且零均值、单位方差，$`\mathbb E[qk]=0`$，$`\mathbb E[q^2k^2]=1`$。各乘积不相关时方差相加得 $`d_k`$，除以 $`\sqrt{d_k}`$ 后方差除以 $`d_k`$。

```math
\begin{aligned}
\mathbb E[q_a k_a]&=\mathbb E[q_a]\mathbb E[k_a]=0,\\[0pt]
\mathbb E[(q_a k_a)^2]&=\mathbb E[q_a^2]\mathbb E[k_a^2]=1,\\[0pt]
{\mathrm{Var}}(q_a k_a)&=1-0^2=1.
\end{aligned}
```

再假设不同特征上的乘积互不相关。和的方差就等于各项方差之和。$`d_k`$ 项相加后的方差为 $`d_k`$，标准差为 $`\sqrt{d_k}`$。乘一个常数时，方差乘这个常数的平方。因此

```math
{\mathrm{Var}}\!\left(\frac{q_i k_j^\top}{\sqrt{d_k}}\right)
=\frac{1}{d_k}\,d_k=1.
```

如果 $`d_k=64`$，未缩放分数的标准差在这些假设下是 8。把 $`[8,0]`$ 直接送进 Softmax，第一项权重约为 0.9997。除以 8 后变成 $`[1,0]`$，第一项约为 0.7311。前一种情况下再稍微增加分数，概率几乎不变，梯度也容易很小。

这些独立性假设用来解释缩放的动机。训练后的查询和键可能相关，尤其是它们来自同一输入时，缩放后的实际方差不保证等于 1。

### 每一行怎样分配一份权重？

令 $`s_{ij}`$ 为缩放后的分数。固定查询 $`i`$，候选键为 $`j=1,\ldots,T`$。Softmax 把实数转成非负并且总和为 1 的权重。它们可以当作固定查询下对离散位置的分布来计算加权平均，不能直接解释成某个指代判断正确的概率。

```math
s_{ij}=\frac{q_i k_j^\top}{\sqrt{d_k}},\qquad
P_{ij}=\frac{\exp(s_{ij})}{\sum_{\ell=1}^{T}\exp(s_{i\ell})}
```

分母里不变的是 $`i`$，变化的是键的位置 $`\ell`$。所以代码里要在最后一维做 Softmax。将分子和分母同乘 $`\exp(-m_i)`$，其中 $`m_i`$ 是本行最大分数，概率不变，指数的自变量却都不大于 0。这样即使分数是 $`[1000,1001]`$，也能用 $`[-1,0]`$ 安全计算。

### 算出“它”分给“小猫”的 67.9%

读第 4 行。查询始终是 $`[2,0.2]`$，只更换键。键宽是 2，各个点积都要除以 $`\sqrt 2`$。为了让指数容易算，再减去这一行最大的缩放分数 $`m=4/\sqrt{2}`$。

| 键 | 原始点积 | 缩放分数 $`s`$ | $`e^{s-m}`$ |
|---|---:|---:|---:|
| 小猫 $`[2,0]`$ | 4 | 2.828 | 1 |
| 钻进 $`[0,1.4]`$ | 0.28 | 0.198 | 0.0720 |
| 纸箱 $`[1,1]`$ | 2.2 | 1.556 | 0.2800 |
| 它 $`[0.5,0]`$ | 1 | 0.707 | 0.1199 |

用未舍入的数相加，最后一列合计约 1.472。“小猫”的权重是 $`1/1.472\approx0.679`$。这就是第一张图上最粗那条线的 67.9%。若沿用刚才的值向量设定，读回的那个坐标约为 $`0.679\times10=6.79`$。

### 一行权重怎样读回向量？

取输出的第 $`b`$ 个特征。每个位置的值向量都贡献自己的第 $`b`$ 项，贡献比例由同一行权重决定。

```math
O_{ib}=\sum_{j=1}^{T}P_{ij}V_{jb},\qquad
\underbrace{O}_{T\times d_v}=
\underbrace{P}_{T\times T}\underbrace{V}_{T\times d_v}
```

```math
\boxed{O={\mathrm{softmax}}_{\rm row}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}
```

<a name="numbers"></a>

## 两个词的完整手算

前面用四个词跟踪了一个权重。现在单独做一道两词练习，从投影一直算到输出和反向梯度。这里特意把键宽缩到 1，方便在纸上算完所有格子。取 $`T=D=d_v=2`$，$`d_k=1`$，输入用二阶单位矩阵 $`I_2`$。这样左乘 $`X`$ 会保留权重矩阵，方便检查每个分量。$`\ln`$ 是自然对数，选择 $`\ln 3`$ 是因为 $`\exp(\ln 3)=3`$。

```math
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
W_Q=\begin{bmatrix}0\\1\end{bmatrix},\quad
W_K=\begin{bmatrix}0\\\ln 3\end{bmatrix},\quad
W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix}
```

**先算投影，再算匹配。** $`Q=W_Q`$，$`K=W_K`$，$`V=W_V`$。键宽只有 1，故缩放因子也是 1。

```math
S=\begin{bmatrix}0\\1\end{bmatrix}
\begin{bmatrix}0&\ln3\end{bmatrix}
=\begin{bmatrix}0&0\\0&\ln3\end{bmatrix}
```

第一行的两个分数都是零，取指数得到 $`[1,1]`$，平分权重。第二行取指数得到 $`[1,3]`$，第二项是第一项的三倍。

```math
P=\begin{bmatrix}1/2&1/2\\1/4&3/4\end{bmatrix}
```

第二个位置的输出是 $`\tfrac14[2,0]+\tfrac34[0,4]=[0.5,3]`$。试着在纸上算出第一行，再看下面的乘法。

```math
O=\begin{bmatrix}1/2&1/2\\1/4&3/4\end{bmatrix}
\begin{bmatrix}2&0\\0&4\end{bmatrix}
\quad=\begin{bmatrix}1&2\\1/2&3\end{bmatrix}
```

现在回答开头的问题。若每行 $`v_j`$ 都等于 $`v`$，那么 $`o_i=(\sum_j P_{ij})v=v`$。查询可能改变了权重，输出却完全相同。这就是为什么核对实现时要同时看权重和输出。

<a name="mask"></a>

## 因果掩码与热力图

如果模型用前面的词预测下一个词，训练时整句话已经在内存里。假如第一个位置能读到第二个位置，就有机会直接看见预测目标。因果掩码规定查询 $`i`$ 只能读取满足 $`j\le i`$ 的位置，当前位置自己仍然可读。

```math
M_{ij}=\begin{cases}0&j\le i\\-\infty&j\gt{}i\end{cases}
\qquad P={\mathrm{softmax}}_{\rm row}(S+M)
```

为什么加负无穷而不直接把分数改为零？因为 $`\exp(0)=1`$，零分仍然会分到权重，而 $`\exp(-\infty)`$ 的极限是零。两词算例第一行会由 $`[0,0]`$ 变为 $`[0,-\infty]`$，归一化后为 $`[1,0]`$。第一行输出变成 $`[2,0]`$，第二行仍为 $`[0.5,3]`$。

回到“小猫、钻进、纸箱、它”四个词。热力图把每个查询的分配比例各画一行。先保持交互图默认温度为 1，也就是不做额外缩放，不开掩码。左下角 0.679 就是前面算出的 67.9%。如果换成“小猫”去读“它”，你猜右上角也会是这个数吗？

<!-- book:widget:heat -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/attention-3.png">
  <img src="../images/figures/attention-3.png" width="100%" alt="图 4.1-3　每个查询在四个键上分到的注意力">
</picture>

**图 4.1-3　每个查询在四个键上分到的注意力。** 先选第 4 行“它”，再选第 1 列“小猫”。对应分数约为 2.828，在这一行归一化后得到约 0.679。把行列换过来是另一项查询，权重变成 0.166。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#attention/mask)
<!-- /book -->

现在读右上角。第 1 行的查询来自“小猫”，第 4 列的键来自“它”。回看点积图，第 1 行是 $`[2,0,1,0.5]`$。四项都除以 $`\sqrt{2}`$，减去这一行的最大值再取指数，约得 $`[1,0.243,0.493,0.346]`$。这次要取最后一项，它分到 $`0.346/2.082\approx0.166`$，也就是 16.6%。交换行列后，参与比较的查询变了，分母也跟着变了。

再打开因果掩码。第 1 个词此时还看不到第 4 个词，右上角的 0.166 变成了横线“—”，表示这一格被遮住，权重为 0。第一行的全部权重都落在“小猫”自己身上，左上角显示 1.000。最后一行能看到的词没有变，左下角仍是 0.679。

### 掩码叠在一起时看哪一行？

批处理中常把短序列补到相同长度。补出来的位置叫填充位（padding）。因果掩码检查先后次序，填充掩码判断某个位置是否真的有词。二者都允许的位置才能读。勾选“末位改成填充”来模拟右填充。最后一个位置不再作为键，最后一行也跳过计算。

手写实现遇到一整行都不可读时要先决定规则。朴素的 Softmax 会出现 $`-\infty-(-\infty)`$，产生未定义的值。一个明确的做法是跳过无效查询，或在归一化前替换整行分数，并在归一化后将这行输出清零。对有效查询则应检查为什么一个可读键都没有。本节基础代码只处理非空、无填充的序列，因果掩码永远保留对角线。

屏蔽位置的分数趋于负无穷时，指数趋于零。只要还有一个有限的合法分数，归一化后屏蔽处就分不到任何权重。

<a name="backward"></a>

## 梯度如何流回 Q、K、V

给注意力的输出接上一个标量损失 $`\mathcal L`$。上游告诉我们 $`G=\partial\mathcal L/\partial O`$，形状和 $`O`$ 都是 $`T\times d_v`$。下面按前向计算的相反顺序，先算值和权重，再算分数、查询和键。记 $`\nabla_Z\mathcal L`$ 为与 $`Z`$ 同形、每项都是对应偏导数的矩阵。

固定值位置 j 和特征 b，$`\sum_i P_{ij}G_{ib}=\sum_i(P^\top)_{ji}G_{ib}`$。固定查询 i 和键 j，$`\sum_b G_{ib}V_{jb}=(GV^\top)_{ij}`$。两次消去的轴不同。

把缩放系数暂放到最后。查询分量收到 $`\sum_j E_{ij}K_{ja}`$，键分量收到 $`\sum_i E_{ij}Q_{ia}`$，对应 $`EK`$ 和 $`E^\top Q`$。前向右乘的是 $`K^\top`$，反传给 Q 时再转置一次就还原成 K。两式都要除以 $`\sqrt{d_k}`$。

### 从输出拆回两个因子

因为 $`O_{ib}=\sum_jP_{ij}V_{jb}`$，只改变一个 $`V_{jb}`$ 会影响所有行的第 $`b`$ 项。把这些贡献加起来即可。相反，改变 $`P_{ij}`$ 会影响第 $`i`$ 行的每个特征。

```math
\begin{aligned}
\frac{\partial\mathcal L}{\partial V_{jb}}&=\sum_i P_{ij}G_{ib},\\[0pt]
H_{ij}=\frac{\partial\mathcal L}{\partial P_{ij}}&=\sum_b G_{ib}V_{jb}.
\end{aligned}
```

```math
\nabla_V\mathcal L=P^\top G,\qquad H=GV^\top
```

第一个结果为 $`T\times d_v`$，第二个为 $`T\times T`$。$`P^\top`$ 把所有查询送回来的梯度，按各自读取的比例汇总到同一行值向量上。

### 一行 Softmax 为什么出现加权平均？

固定一行，暂时省略下标 $`i`$。令 $`p_j=e^{s_j}/Z`$，$`Z=\sum_\ell e^{s_\ell}`$。对 $`s_k`$ 求导时，分子只在 $`j=k`$ 时变化，分母却总会变化。用 $`\mathbf 1_{j=k}`$ 表示相等时取 1、否则取 0 的指示函数。

单行内，同类导数为 $`p_k(1-p_k)`$，异类为 $`-p_jp_k`$。上游量记 h，合起来是 $`h_kp_k(1-p_k)-p_k\sum_{j\ne k}h_jp_j=p_k(h_k-\sum_jp_jh_j)`$。

```math
\begin{aligned}
\frac{\partial p_j}{\partial s_k}
&=\frac{\mathbf 1_{j=k}e^{s_j}Z-e^{s_j}e^{s_k}}{Z^2}\\[0pt]
&=p_j(\mathbf 1_{j=k}-p_k).
\end{aligned}
```

上游梯度为 $`H_{ij}`$。同一分数会影响同一行的所有概率，所以要对所有 $`j`$ 求和。记分数梯度为 $`E`$。

```math
\begin{aligned}
E_{ik}&=\sum_j H_{ij}P_{ij}(\mathbf 1_{j=k}-P_{ik})\\[0pt]
&=P_{ik}\left(H_{ik}-\sum_j P_{ij}H_{ij}\right).
\end{aligned}
```

括号里是当前位置的梯度减去本行加权平均梯度。把 $`E_{ik}`$ 对 $`k`$ 求和会得到零，和“所有分数加同一个数，Softmax 不变”相吻合。固定的被屏蔽位置不传递分数梯度。

### 从分数回到输入

在 $`s_{ij}`$ 中对 $`Q_{ia}`$ 求导，剩下 $`K_{ja}/\sqrt{d_k}`$。把所有键的贡献加起来。对键求导时，改成对所有查询求和。

```math
\nabla_Q\mathcal L=\frac{EK}{\sqrt{d_k}},\qquad
\nabla_K\mathcal L=\frac{E^\top Q}{\sqrt{d_k}}
```

$`Q=XW_Q`$ 的权重在所有词元间共享。$`(W_Q)_{ab}`$ 每次都会被输入第 $`a`$ 个特征乘一次。因此，汇总第 $`b`$ 个输出方向的梯度要左乘 $`X^\top`$。键和值同理。

```math
\nabla_{W_Q}\mathcal L=X^\top\nabla_Q\mathcal L,\qquad
(D\times T)(T\times d_k)\longrightarrow D\times d_k
```

$`X`$ 同时经过三条分支。某个输入分量微小变化时，三条路径都对最终损失有贡献，所以它们的梯度要相加。

```math
\begin{aligned}
\nabla_X\mathcal L={}&(\nabla_Q\mathcal L)W_Q^\top\\[0pt]
 &+(\nabla_K\mathcal L)W_K^\top\\[0pt]
 &+(\nabla_V\mathcal L)W_V^\top.
\end{aligned}
```

### 用刚才的数字验算一次

暂时把损失取为第二行第一项 $`\mathcal L=O_{21}`$，它只是用来追踪梯度的标量。这样 $`G`$ 只有第 2 行第 1 列是 1。$`H`$ 第二行为 $`[2,0]`$，加权平均为 $`0.25\times2+0.75\times0=0.5`$。

```math
\begin{aligned}
E_{21}&=0.25(2-0.5)=0.375,\\[0pt]
E_{22}&=0.75(0-0.5)=-0.375.
\end{aligned}
```

第一行分数梯度为零。把 $`E`$ 的第二行乘以 $`K`$，得到第二个查询的梯度 $`-0.375\ln 3`$。两个键的梯度分别为 $`0.375`$ 和 $`-0.375`$。值向量第一维分别收到 $`0.25`$ 和 $`0.75`$，第二维都收到零。配套练习中的 `test_paper_example` 会逐项检查这组数字。

本例 G 仅第二行第一列为 1，故 H 第二行是 $`(2,0)`$。$`EK`$ 第二项为 $`0.375\cdot0-0.375\ln3`$。$`E^\top Q`$ 取 E 第二行竖排，$`P^\top G`$ 第一列取 P 第二行竖排，第二列全零。

```math
G=\begin{bmatrix}0&0\\[0pt]
1&0\end{bmatrix},\quad H=GV^\top=\begin{bmatrix}0&0\\[0pt]
2&0\end{bmatrix},\quad E=\begin{bmatrix}0&0\\[0pt]
3/8&-3/8\end{bmatrix}.
```

<a name="torch"></a>

## 用 PyTorch 写一个注意力头

现在把一个句子扩展到 $`B`$ 个等长句子，输入变成 $`B\times T\times D`$。增加的批量维只用于并行计算。第一个样本里的查询不能读到第二个样本里的键。下面的代码只做单头自注意力，省略了多头拼接、输出投影、位置编码和随机失活。

<!-- book:code:attention -->
<a name="code-attention"></a>

[查看源文件 `attention.py`](../../labs/solutions/attention.py)

```python
"""单头自注意力。输入的最后两轴依次为词元、特征。"""
import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k, d_v):
        super().__init__()
        self.q = nn.Linear(d_in, d_k, bias=False)
        self.k = nn.Linear(d_in, d_k, bias=False)
        self.v = nn.Linear(d_in, d_v, bias=False)

    def forward(self, x, causal=False):
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if causal:
            t = x.size(-2)
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, -torch.inf)
        p = scores.softmax(dim=-1)
        return p @ v, p
```

**预期输出 · 仅定义，不打印**

输入形状为 [1,4,8]，每个值向量有 3 个数。SelfAttention 依次返回 [1,4,3] 的加权输出和 [1,4,4] 的注意力权重，每行权重之和为 1。
<!-- /book -->

### 把每一段代码翻译回公式

用四词示例检查时，单个样本应该产出 4 行、每行 3 个数。下面故意改用两条长度为 5 的序列，检查代码能否接受不同的句长、键宽和值宽。

1. `nn.Linear(d_in, d_k, bias=False)` 表示从输入宽度 $`D`$ 映射到键宽 $`d_k`$。PyTorch 把参数存成 $`d_k\times D`$，恰好是上文 $`W_Q`$ 的转置。因此 `self.q(x)` 已经做了数学记号中的 $`XW_Q`$，不需要再手动转置参数。
2. 三个线性层对最后一维做投影。这次每批有两句、每句五个词，即 $`B=2,T=5`$。取输入宽度 $`D=4`$，键宽 $`d_k=3`$，值宽 $`d_v=4`$，得到 `q, k` 的形状均为 `[2, 5, 3]`，`v` 为 `[2, 5, 4]`。
3. `k.transpose(-2, -1)` 只交换最后两维，得到 `[2, 3, 5]`。批量矩阵乘法 `@` 在每个句子内独立得到一张 `[5, 5]` 分数表。`q.size(-1)` 是 3，刚好是点积累加的项数。
4. `triu(1)` 只选取主对角线上方。`masked_fill` 把这些未来位置设成负无穷。这里布尔值 `True` 表示需要覆盖。若直接向 PyTorch 的 `scaled_dot_product_attention` 传布尔 `attn_mask`，该接口的 `True` 表示允许读取，两处含义相反。
5. `scores.softmax(dim=-1)` 给每个查询独立归一化。最后的 `p @ v` 把 `[2, 5, 5]` 和 `[2, 5, 4]` 合成 `[2, 5, 4]`。多返回一张 `p` 方便你检查每个位置。

先调用 `super().__init__()` 初始化模块，再登记投影层。三维 `@` 各批单独算。`triu(1)` 只取主对角线上方，`device=x.device` 保持设备一致。`[T,T]` 掩码会复制使用到 B 个批内样本。

### 怎么知道自己实现对了？

可以把 PyTorch 的缩放点积注意力函数当作对照。给单头输入增加一个长度为 1 的头轴。把值临时设成 $`T`$ 阶单位矩阵，此时 $`PI_T=P`$，直接从标准函数的输出就能取到权重。再换回实际的值，检查正常输出和梯度。练习包的 `attention_oracle` 实现了这两次核对。

若接口按 `[B,H,T,d]` 排列，单头就是 H 等于 1。`unsqueeze(1)` 加头轴，返回后 `squeeze(1)` 只去这根轴。

只验证形状和行和还不够。任意单位矩阵都满足“非负、行和为 1”，它却会让每个词只读自己。

<a name="practice"></a>

## 排查与手写练习

### 形状正确，为什么输出还会错？

| 观察到的现象 | 先做的检查 | 可能的错误 |
|---|---|---|
| 每列的和是 1，每行却不一定 | 打印 `p.sum(-1)` | 在查询轴上做了 Softmax |
| 只有 $`d_k=1`$ 的例子能通过 | 改为两个特征，保持输入不变 | 忘记除以 $`\sqrt{d_k}`$ |
| 后面的词改变了前面输出 | 仅替换最后一个词并打开因果模式 | 掩码方向反了或完全没用 |
| 前向看起来没问题，某条投影梯度为空 | 对输出乘一个非零探针再求和 | 中途调用了 `detach()` |

### 换序后会发生什么？

把所有词的行同时重排，用置换矩阵 $`R`$ 表示。未加入位置编码、掩码和随机失活时，$`Q,K,V`$ 依次变为 $`RQ,RK,RV`$。分数变成 $`RSR^\top`$，每行内的指数和不随列重排而改变，因此权重变为 $`RPR^\top`$。

```math
O'=(RPR^\top)(RV)=RPV=RO
```

这种“输入换顺序，输出跟着换顺序”的性质叫置换等变。三角掩码绑定的是位置的先后关系，任意重排行后再套同一张三角掩码，一般会改变能够读取的词，结论随之失效。

`detach()` 会切断上游路径。即使没切断，普通中间量也不会默认保存 `.grad`。要观察它，先调用 `retain_grad()` 再反传。

交换两个词相当于左乘交换矩阵 R。交换两次回原序，$`R^\top R=I`$，所以 $`(RPR^\top)(RV)=RPV`$。这个检验要求没有固定位置差异或未同步变换的掩码。

```math
R=\begin{bmatrix}0&1\\[0pt]
1&0\end{bmatrix},\quad R\begin{bmatrix}a\\[0pt]
b\end{bmatrix}=\begin{bmatrix}b\\[0pt]
a\end{bmatrix}.
```

`list(zip(*[[1,2],[3,4]]))` 得 `[(1,3),(2,4)]`。星号把两行拆成两个参数，zip 每次取同一列。先试非方阵，避免把转置写成原样。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 输入形状是 [2, 5, 4]，键宽 3，值宽 6。输出形状是什么？**

- A. [2, 5, 3]
- B. [2, 5, 6]
- C. [2, 5, 5]

<details>
<summary>核对答案与理由</summary>

**B**　分数表是 [2, 5, 5]。聚合时消掉键的位置轴，留下查询的 5 个位置和值的 6 个特征。

</details>

**2. 每个位置的值向量完全相同，改变查询会怎样？**

- A. 输出一定改变
- B. 所有权重都变成一样
- C. 权重可能变化，输出不变

<details>
<summary>核对答案与理由</summary>

**C**　这一行的权重之和固定为 1。相同向量的归一化加权平均仍是它自己。

</details>

**3. 只看形状、非负性与行和，哪种错误仍能通过？**

- A. 把权重直接返回为单位阵
- B. 把每个权重都改成 −1
- C. 丢掉一列

<details>
<summary>核对答案与理由</summary>

**A**　单位阵形状正确、非负、每行和为 1。用值矩阵为单位阵的标准注意力对照，才能逐个核对实际应有的权重。

</details>
<!-- /book -->

先在网页上完成 `solve(q, k, v, causal)`，练习稳定归一化和掩码。再打开配套包里的 `labs/unit/attention.py`，从输入开始手写三个投影和前向计算。网页样例通过后，试着不看答案重新实现一遍。

想复核上面的八个权重梯度，运行 `python -m labs.gradients attention`，把 `Q2` 行与手算的负数对照。若把求导对象换成第一行输出，哪些坐标会变？[三种核对办法](../guide/setup.md#gradients)解释了各列的含义。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-attention"></a>

#### 计算自注意力

给定查询、键和值，返回每个位置读回的向量。每一行是一个词元。先对每个查询计算缩放点积，再做稳定的 Softmax 和加权平均。

- q、k　T 行、每行 dₖ 个数。
- v　T 行，宽度可以和键不同。
- causal　为 true 时，第 i 行只能读第 0 到 i 行。

返回 T 行，每行与 v 一样宽。只返回加权结果，不返回权重。

```python
import math

def solve(q, k, v, causal):
    # q、k、v 均为二维列表
    out = []
    for i, query in enumerate(q):
        # 获取可见键，算出权重，读回一行
        pass
    return out
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#attention/ide/attention)

**两词手算**

输入　`[[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]],false]`

输出　`[[1,2],[0.5,3]]`

第一行平分，第二行分到 1/4 和 3/4。

<details>
<summary>逐步提示</summary>

1. 固定一行查询，用 zip 对齐查询和键的特征。除以键宽的平方根。
2. 若限制因果关系，直接截取 k[:i+1] 和 v[:i+1]。先减最大分数，再求指数。
3. zip(*v) 能取出值矩阵的各列。对每一列使用同一组权重。

</details>

<details>
<summary>查看本题 6 组测试</summary>

**两词手算**

```json
{"input":[[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]],false],"expected":[[1,2],[0.5,3]]}
```

第一行平分，第二行分到 1/4 和 3/4。

**因果方向**

```json
{"input":[[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]],true],"expected":[[2,0],[0.5,3]]}
```

第一行只能读自己，第二行仍能读到两行。

**按键宽缩放**

```json
{"input":[[[1,0],[0,1]],[[1,0],[0,1]],[[1],[0]],false],"expected":[[0.669761549],[0.330238451]]}
```

键宽为 2，分数要除以 √2。值宽只有 1。

**大分数**

```json
{"input":[[[1000],[1000]],[[1],[2]],[[1],[3]],true],"expected":[[1],[3]]}
```

每行先减去最大分数，再取指数。

**三行不同宽度**

```json
{"input":[[[0],[0],[0]],[[1],[-2],[7]],[[2,1,0],[4,3,2],[9,5,4]],true],"expected":[[2,1,0],[3,2,1],[5,3,2]]}
```

分数都相等时应得到可见值的算术平均。

**单个词元**

```json
{"input":[[[3,-1]],[[2,4]],[[7,-2,0]],false],"expected":[[7,-2,0]]}
```

只有自己可读时，权重应为 1。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(q, k, v, causal):
    out = []
    for i, query in enumerate(q):
        n = i + 1 if causal else len(k)
        scores = [sum(a*b for a,b in zip(query, key))
                  / math.sqrt(len(key)) for key in k[:n]]
        m = max(scores)
        w = [math.exp(s - m) for s in scores]
        out.append([sum(a*b for a,b in zip(w, col)) / sum(w)
                    for col in zip(*v[:n])])
    return out
```

</details>

<a name="exercise-project"></a>

#### 从输入生成 Q、K、V

输入一个序列和三个右乘投影矩阵，返回查询、键和值三张表。这一步把数学记号 XW 和后续的注意力计算连接起来。

- x　T 行 D 列。
- wq、wk　D 行，列数相同。
- wv　D 行，列数可与 wq 不同。

返回三项列表 [Q, K, V]。这里给出的是数学右乘矩阵，无需使用 PyTorch 的存储方向。

```python
def solve(x, wq, wk, wv):
    def project(w):
        # 计算 x @ w，返回二维列表
        pass
    return [project(wq), project(wk), project(wv)]
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#attention/ide/project)

**单位输入**

输入　`[[[1,0],[0,1]],[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]]]`

输出　`[[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]]]`

单位矩阵左乘后，三张表应与参数相同。

<details>
<summary>逐步提示</summary>

1. 输出的行数与 x 相同，列数来自对应的权重矩阵。
2. 将 zip(*w) 变成列表以便多次遍历。对输入行和权重列做内积。

</details>

<details>
<summary>查看本题 3 组测试</summary>

**单位输入**

```json
{"input":[[[1,0],[0,1]],[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]]],"expected":[[[0],[1]],[[0],[1.0986122886681096]],[[2,0],[0,4]]]}
```

单位矩阵左乘后，三张表应与参数相同。

**非方阵**

```json
{"input":[[[2,1,-1],[0,1,0]],[[1,2],[0,-1],[2,0]],[[2,1],[1,0],[1,1]],[[3],[1],[1]]],"expected":[[[0,3],[0,-1]],[[4,1],[1,0]],[[6],[1]]]}
```

D 是 3，被内积消掉，每张表保留 2 个词元。

**单行**

```json
{"input":[[[2]],[[3]],[[4]],[[1,-1]]],"expected":[[[6]],[[8]],[[2,-2]]]}
```

留着词元轴。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, wq, wk, wv):
    def project(w):
        cols = list(zip(*w))
        return [[sum(a*b for a,b in zip(row,col))
                 for col in cols] for row in x]
    return [project(wq), project(wk), project(wv)]
```

</details>

**完整手写任务**　补全 [labs/unit/attention.py](../../labs/unit/attention.py)，从 仓库或练习包根目录运行 `python -m labs.check attention`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

> 单头注意力有两次关键的求和。第一次沿特征求和，决定词与词有多匹配。第二次沿位置求和，决定每个查询读回什么内容。下一节让多个头各自计算权重。到 6.2 节，你还会给这里的查询和值投影加上低秩分支。

<a name="sources"></a>

## 参考与阅读建议

- [Vaswani 等，Attention Is All You Need，§3.2.1–3.2.3](https://arxiv.org/pdf/1706.03762#page=4) 给出了缩放点积、方差动机与解码器掩码。本节补出逐分量的反向传播。
- [Harvard NLP，The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) 展示了打分、遮挡、归一化和取值的代码顺序。这里单独保留一个注意力头，去掉随机失活以便手算。
- [斯坦福 CS336，Assignment 1 实现接口](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/adapters.py) 将缩放点积和多头投影分开检查。本节参考这种拆法设计网页题和完整模块，测试数据独立编写。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用于核对存储方向、掩码语义及单元测试的参照输出。

句子、热力图、手算数字均为教学示例，图中的权重没有从真实语言模型中提取。

<!-- book:footer -->
---

← 上一节 [3.3 LSTM 与 GRU](gates.md)　·　[全书目录](../../README.md#contents)　·　下一节 [4.2 多头注意力](heads.md) →
<!-- /book -->

# Self-Attention 自注意力

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#attention) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#attention/ide) · [手写接口](../../labs/unit/attention.py) · [参考实现](../../labs/solutions/attention.py) <!-- handbook-navigation -->

“小猫钻进纸箱，它睡着了。”读到“它”时，怎样把“小猫”的信息带过来？我们先看一个词怎样读取上下文，再把同一件事写成矩阵乘法，最后亲手实现一个注意力头。

<!-- widget:flow -->

## 一句话里的三种角色 {#qkv}

假如每个词只能看到自己的初始向量，两个句子里的“它”就很难区分。“小猫钻进纸箱，它睡着了”和“小猫钻进纸箱，它塌了”需要依靠不同线索。上图只截取了前四个词块。读到这里，后半句还没出现，不能要求模型提前知道答案。图中的数字是教学设定，用来观察信息如何汇合。

把前三个词写在三张卡片上。现在单独拿来一句问题“谁会睡觉”，用这句话去匹配卡片的索引词，然后读取匹配到的内容。问题来自外部，这是一次使用**外部查询**的注意力计算。如果每张卡片也能根据自己的内容提出问题，所有卡片都从同一组卡片取信息，就得到了自注意力。

### 为什么一个词要变成三个向量？

同一个“小猫”，在三个步骤里承担的工作不同。把它的输入向量记为行向量 $x_i$，下标 $i$ 表示第几个位置。

| 名称 | 它回答的问题 | 在哪一步使用 |
|---|---|---|
| 查询 Query，$q_i$ | 当前位置想找什么？ | 和每一个候选键做内积 |
| 键 Key，$k_j$ | 第 $j$ 个位置能匹配什么？ | 给各个查询提供匹配依据 |
| 值 Value，$v_j$ | 读到第 $j$ 个位置会取走什么内容？ | 在输出中按权重相加 |

查询与键需要能比较，内容却可以有另一套维度。比如用两项特征决定相关程度，用三项特征描述内容。所以查询和键的宽度必须一致，值的宽度可以单独选择。

这里的三个角色都通过可学习的线性变换产生。整个句子共用同一套查询权重，也共用同一套键权重和值权重。三个角色各有自己的参数，输入来自同一条序列，这就是 Self 的含义。

$$
q_i=x_iW_Q,\qquad k_i=x_iW_K,\qquad v_i=x_iW_V
$$

> 做一次预测前，先猜一下。如果把所有值向量改成完全相同的向量，改变一个查询还能改变最后的加权平均吗？在第 04 步算出答案后再回来想一遍。

## 从向量到矩阵 {#shapes}

先只看一个句子，忽略批量。$T$ 是词元个数，词元指分词后模型处理的基本单位。每个词元有 $D$ 个输入特征，把它们一行一个地排成矩阵 $X$。令 $d_k$ 为查询和键的宽度，$d_v$ 为值的宽度。下表用 5 个词元、每个词元 4 个特征演示。

| 量 | 数学形状 | 本例 | 一行的含义 |
|---|---|---|---|
| $X$ | $T\times D$ | $5\times4$ | 一个词元的输入 |
| $W_Q,W_K$ | $D\times d_k$ | $4\times3$ | 一个输入特征对各输出的系数 |
| $Q,K$ | $T\times d_k$ | $5\times3$ | 一个查询或一个键 |
| $W_V$ | $D\times d_v$ | $4\times4$ | 一个输入特征对值的贡献系数 |
| $V$ | $T\times d_v$ | $5\times4$ | 一个候选位置的内容 |
| $S,P$ | $T\times T$ | $5\times5$ | 一个查询对所有键的分数或权重 |
| $O$ | $T\times d_v$ | $5\times4$ | 这个位置读回的向量 |

### 第一步，生成三张表

$x_iW_Q$ 可以逐行计算。把所有行叠起来，同样的计算只需一次矩阵乘法。矩阵相乘时，左边的列数必须等于右边的行数。这里被求和的正是输入的 4 个特征。

$$
\underbrace{X}_{5\times4}\underbrace{W_Q}_{4\times3}
=\underbrace{Q}_{5\times3}
$$

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

### 第二步，为什么要转置 K？

第 $i$ 个查询和第 $j$ 个键都是行向量。它们的内积需要让对应特征相乘再求和。以 $q_i=[1,2,0]$ 和 $k_j=[3,1,4]$ 为例，内积为 $1\times3+2\times1+0\times4=5$。把键变成一列，行乘列恰好做了这件事。

$$
q_i k_j^\top=\sum_{a=1}^{d_k}Q_{ia}K_{ja}
$$

$K^\top$ 的第 $j$ 列刚好是 $k_j^\top$。一次矩阵乘法就能得到所有位置之间的分数。下图可以逐格检查一次行乘列。

<!-- widget:matrix -->

检查结果时，先说清**两条保留下来的轴各代表什么**。第一条是发出查询的位置，第二条是提供键的位置。$Q^\top K$ 也能乘，但会得到 $3\times3$ 的特征关系，回答不了“第 2 个词应该读第 5 个词多少”这个问题。

### 为什么有的教材写成 KᵀQ？

有些教材把词元按列放。设 $X_c=X^\top$，于是 $X_c$ 的形状为 $4\times5$。由乘积转置规则，$Q_c=Q^\top=W_Q^\top X_c$，形状为 $3\times5$。此时一个查询占一列，要在每列内部对所有键做归一化。

$$
K_c^\top Q_c=K Q^\top=(QK^\top)^\top
$$

令按列归一化得到的权重为 $P_c$，那么 $P_c=P^\top$。列向量约定下的输出为 $V_cP_c$，转回行向量后，$(V_cP_c)^\top=P V$。分数、归一化轴、聚合顺序要一起变。只把 $Q$ 和 $K$ 互换，通常会得到另一种计算。

## 从分数到权重 {#softmax}

### 为什么除以键宽的平方根？

把一个查询和一个键的第 $a$ 个分量分别记作 $q_a,k_a$。先做一个分析尺度的假设。它们互相独立，均值均为零，方差均为 1。期望 $\mathbb E$ 表示按概率取平均，方差 $\operatorname{Var}$ 描述与均值的偏离程度。

$$
\begin{aligned}
\mathbb E[q_a k_a]&=\mathbb E[q_a]\mathbb E[k_a]=0,\\
\mathbb E[(q_a k_a)^2]&=\mathbb E[q_a^2]\mathbb E[k_a^2]=1,\\
\operatorname{Var}(q_a k_a)&=1-0^2=1.
\end{aligned}
$$

再假设不同特征上的乘积互不相关。和的方差就等于各项方差之和。$d_k$ 项相加后的方差为 $d_k$，标准差为 $\sqrt{d_k}$。乘一个常数时，方差乘这个常数的平方。因此

$$
\operatorname{Var}\!\left(\frac{q_i k_j^\top}{\sqrt{d_k}}\right)
=\frac{1}{d_k}\,d_k=1.
$$

如果 $d_k=64$，未缩放分数的标准差在这些假设下是 8。把 $[8,0]$ 直接送进 Softmax，第一项权重约为 0.9997。除以 8 后变成 $[1,0]$，第一项约为 0.7311。前一种情况下再稍微增加分数，概率几乎不变，梯度也容易很小。

这些独立性假设用来解释缩放的动机。训练后的查询和键可能相关，尤其是它们来自同一输入时，缩放后的实际方差不保证等于 1。

### 每一行怎样分配一份权重？

令 $s_{ij}$ 为缩放后的分数。固定查询 $i$，候选键为 $j=1,\ldots,T$。Softmax 把实数转成非负并且总和为 1 的权重。它们可以当作固定查询下对离散位置的分布来计算加权平均，不能直接解释成某个指代判断正确的概率。

$$
s_{ij}=\frac{q_i k_j^\top}{\sqrt{d_k}},\qquad
P_{ij}=\frac{\exp(s_{ij})}{\sum_{\ell=1}^{T}\exp(s_{i\ell})}
$$

分母里不变的是 $i$，变化的是键的位置 $\ell$。所以代码里要在最后一维做 Softmax。将分子和分母同乘 $\exp(-m_i)$，其中 $m_i$ 是本行最大分数，概率不变，指数的自变量却都不大于 0。这样即使分数是 $[1000,1001]$，也能用 $[-1,0]$ 安全计算。

### 一行权重怎样读回向量？

取输出的第 $b$ 个特征。每个位置的值向量都贡献自己的第 $b$ 项，贡献比例由同一行权重决定。

$$
O_{ib}=\sum_{j=1}^{T}P_{ij}V_{jb},\qquad
\underbrace{O}_{T\times d_v}=
\underbrace{P}_{T\times T}\underbrace{V}_{T\times d_v}
$$

$$
\boxed{O=\operatorname{softmax}_{\rm row}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}
$$

## 两个词的完整手算 {#numbers}

数字越小，越容易看出每一步改变了什么。取 $T=D=d_v=2$，$d_k=1$，输入用二阶单位矩阵 $I_2$。这样左乘 $X$ 会保留权重矩阵，方便检查每个分量。$\ln$ 是自然对数，选择 $\ln 3$ 是因为 $\exp(\ln 3)=3$。

$$
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
W_Q=\begin{bmatrix}0\\1\end{bmatrix},\quad
W_K=\begin{bmatrix}0\\\ln 3\end{bmatrix},\quad
W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix}
$$

**先算投影，再算匹配。** $Q=W_Q$，$K=W_K$，$V=W_V$。键宽只有 1，故缩放因子也是 1。

$$
S=\begin{bmatrix}0\\1\end{bmatrix}
\begin{bmatrix}0&\ln3\end{bmatrix}
=\begin{bmatrix}0&0\\0&\ln3\end{bmatrix}
$$

第一行的两个分数都是零，取指数得到 $[1,1]$，平分权重。第二行取指数得到 $[1,3]$，第二项是第一项的三倍。

$$
P=\begin{bmatrix}1/2&1/2\\1/4&3/4\end{bmatrix}
$$

第二个位置的输出是 $\tfrac14[2,0]+\tfrac34[0,4]=[0.5,3]$。试着在纸上算出第一行，再看下面的乘法。

$$
O=\begin{bmatrix}1/2&1/2\\1/4&3/4\end{bmatrix}
\begin{bmatrix}2&0\\0&4\end{bmatrix}
\quad=\begin{bmatrix}1&2\\1/2&3\end{bmatrix}
$$

现在回答开头的问题。若每行 $v_j$ 都等于 $v$，那么 $o_i=(\sum_j P_{ij})v=v$。查询可能改变了权重，输出却完全相同。这就是为什么核对实现时要同时看权重和输出。

## 因果掩码与热力图 {#mask}

如果模型用前面的词预测下一个词，训练时整句话已经在内存里。假如第一个位置能读到第二个位置，就有机会直接看见预测目标。因果掩码规定查询 $i$ 只能读取满足 $j\le i$ 的位置，当前位置自己仍然可读。

$$
M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}
\qquad P=\operatorname{softmax}_{\rm row}(S+M)
$$

为什么加负无穷而不直接把分数改为零？因为 $\exp(0)=1$，零分仍然会分到权重，而 $\exp(-\infty)$ 的极限是零。两词算例第一行会由 $[0,0]$ 变为 $[0,-\infty]$，归一化后为 $[1,0]$。第一行输出变成 $[2,0]$，第二行仍为 $[0.5,3]$。

<!-- widget:heat -->

### 掩码叠在一起时看哪一行？

批处理中常把短序列补到相同长度。补出来的位置叫填充位（padding）。因果掩码检查先后次序，填充掩码判断某个位置是否真的有词。二者都允许的位置才能读。上图用右填充，最后一个填充位置既不作为键，也不再展示查询输出。

手写实现遇到一整行都不可读时要先决定规则。朴素的 Softmax 会出现 $-\infty-(-\infty)$，产生未定义的值。一个明确的做法是跳过无效查询，或在归一化前替换整行分数，并在归一化后将这行输出清零。对有效查询则应检查为什么一个可读键都没有。本节基础代码只处理非空、无填充的序列，因果掩码永远保留对角线。

## 梯度如何流回 Q、K、V {#backward}

给注意力的输出接上一个标量损失 $\mathcal L$。上游告诉我们 $G=\partial\mathcal L/\partial O$，形状和 $O$ 都是 $T\times d_v$。下面按前向计算的相反顺序，先算值和权重，再算分数、查询和键。记 $\nabla_Z\mathcal L$ 为与 $Z$ 同形、每项都是对应偏导数的矩阵。

### 从输出拆回两个因子

因为 $O_{ib}=\sum_jP_{ij}V_{jb}$，只改变一个 $V_{jb}$ 会影响所有行的第 $b$ 项。把这些贡献加起来即可。相反，改变 $P_{ij}$ 会影响第 $i$ 行的每个特征。

$$
\begin{aligned}
\frac{\partial\mathcal L}{\partial V_{jb}}&=\sum_i P_{ij}G_{ib},\\
H_{ij}=\frac{\partial\mathcal L}{\partial P_{ij}}&=\sum_b G_{ib}V_{jb}.
\end{aligned}
$$

$$
\nabla_V\mathcal L=P^\top G,\qquad H=GV^\top
$$

第一个结果为 $T\times d_v$，第二个为 $T\times T$。$P^\top$ 把所有查询送回来的梯度，按各自读取的比例汇总到同一行值向量上。

### 一行 Softmax 为什么出现加权平均？

固定一行，暂时省略下标 $i$。令 $p_j=e^{s_j}/Z$，$Z=\sum_\ell e^{s_\ell}$。对 $s_k$ 求导时，分子只在 $j=k$ 时变化，分母却总会变化。用 $\mathbf 1_{j=k}$ 表示相等时取 1、否则取 0 的指示函数。

$$
\begin{aligned}
\frac{\partial p_j}{\partial s_k}
&=\frac{\mathbf 1_{j=k}e^{s_j}Z-e^{s_j}e^{s_k}}{Z^2}\\
&=p_j(\mathbf 1_{j=k}-p_k).
\end{aligned}
$$

上游梯度为 $H_{ij}$。同一分数会影响同一行的所有概率，所以要对所有 $j$ 求和。记分数梯度为 $E$。

$$
\begin{aligned}
E_{ik}&=\sum_j H_{ij}P_{ij}(\mathbf 1_{j=k}-P_{ik})\\
&=P_{ik}\left(H_{ik}-\sum_j P_{ij}H_{ij}\right).
\end{aligned}
$$

括号里是当前位置的梯度减去本行加权平均梯度。把 $E_{ik}$ 对 $k$ 求和会得到零，和“所有分数加同一个数，Softmax 不变”相吻合。固定的被屏蔽位置不传递分数梯度。

### 从分数回到输入

在 $s_{ij}$ 中对 $Q_{ia}$ 求导，剩下 $K_{ja}/\sqrt{d_k}$。把所有键的贡献加起来。对键求导时，改成对所有查询求和。

$$
\nabla_Q\mathcal L=\frac{EK}{\sqrt{d_k}},\qquad
\nabla_K\mathcal L=\frac{E^\top Q}{\sqrt{d_k}}
$$

$Q=XW_Q$ 的权重在所有词元间共享。$(W_Q)_{ab}$ 每次都会被输入第 $a$ 个特征乘一次。因此，汇总第 $b$ 个输出方向的梯度要左乘 $X^\top$。键和值同理。

$$
\nabla_{W_Q}\mathcal L=X^\top\nabla_Q\mathcal L,\qquad
(D\times T)(T\times d_k)\longrightarrow D\times d_k
$$

$X$ 同时经过三条分支。某个输入分量微小变化时，三条路径都对最终损失有贡献，所以它们的梯度要相加。

$$
\begin{aligned}
\nabla_X\mathcal L={}&(\nabla_Q\mathcal L)W_Q^\top\\
 &+(\nabla_K\mathcal L)W_K^\top\\
 &+(\nabla_V\mathcal L)W_V^\top.
\end{aligned}
$$

### 用刚才的数字验算一次

暂时把损失取为第二行第一项 $\mathcal L=O_{21}$，它只是用来追踪梯度的标量。这样 $G$ 只有第 2 行第 1 列是 1。$H$ 第二行为 $[2,0]$，加权平均为 $0.25\times2+0.75\times0=0.5$。

$$
\begin{aligned}
E_{21}&=0.25(2-0.5)=0.375,\\
E_{22}&=0.75(0-0.5)=-0.375.
\end{aligned}
$$

第一行分数梯度为零。把 $E$ 的第二行乘以 $K$，得到第二个查询的梯度 $-0.375\ln 3$。两个键的梯度分别为 $0.375$ 和 $-0.375$。值向量第一维分别收到 $0.25$ 和 $0.75$，第二维都收到零。配套练习中的 `test_paper_example` 会逐项检查这组数字。

## 用 PyTorch 写一个注意力头 {#torch}

现在把一个句子扩展到 $B$ 个等长句子，输入变成 $B\times T\times D$。增加的批量维只用于并行计算。第一个样本里的查询不能读到第二个样本里的键。下面的代码只做单头自注意力，省略了多头拼接、输出投影、位置编码和随机失活。

<!-- code:attention -->

### 把每一段代码翻译回公式

1. `nn.Linear(d_in, d_k, bias=False)` 表示从输入宽度 $D$ 映射到键宽 $d_k$。PyTorch 把参数存成 $d_k\times D$，恰好是上文 $W_Q$ 的转置。因此 `self.q(x)` 已经做了数学记号中的 $XW_Q$，不需要再手动转置参数。
2. 三个线性层对最后一维做投影。取 $B=2,T=5,D=4,d_k=3,d_v=4$，得到 `q, k` 的形状均为 `[2, 5, 3]`，`v` 为 `[2, 5, 4]`。
3. `k.transpose(-2, -1)` 只交换最后两维，得到 `[2, 3, 5]`。批量矩阵乘法 `@` 在每个句子内独立得到一张 `[5, 5]` 分数表。`q.size(-1)` 是 3，刚好是点积累加的项数。
4. `triu(1)` 只选取主对角线上方。`masked_fill` 把这些未来位置设成负无穷。这里布尔值 `True` 表示需要覆盖。若直接向 PyTorch 的 `scaled_dot_product_attention` 传布尔 `attn_mask`，该接口的 `True` 表示允许读取，两处含义相反。
5. `scores.softmax(dim=-1)` 给每个查询独立归一化。最后的 `p @ v` 把 `[2, 5, 5]` 和 `[2, 5, 4]` 合成 `[2, 5, 4]`。多返回一张 `p` 方便你检查每个位置。

### 怎么知道自己实现对了？

可以把 PyTorch 的缩放点积注意力函数当作对照。给单头输入增加一个长度为 1 的头轴。把值临时设成 $T$ 阶单位矩阵，此时 $PI_T=P$，直接从标准函数的输出就能取到权重。再换回实际的值，检查正常输出和梯度。练习包的 `attention_oracle` 实现了这两次核对。

只验证形状和行和还不够。任意单位矩阵都满足“非负、行和为 1”，它却会让每个词只读自己。

## 排查与手写练习 {#practice}

### 形状正确，为什么输出还会错？

| 观察到的现象 | 先做的检查 | 可能的错误 |
|---|---|---|
| 每列的和是 1，每行却不一定 | 打印 `p.sum(-1)` | 在查询轴上做了 Softmax |
| 只有 $d_k=1$ 的例子能通过 | 改为两个特征，保持输入不变 | 忘记除以 $\sqrt{d_k}$ |
| 后面的词改变了前面输出 | 仅替换最后一个词并打开因果模式 | 掩码方向反了或完全没用 |
| 前向看起来没问题，某条投影梯度为空 | 对输出乘一个非零探针再求和 | 中途调用了 `detach()` |

### 换序后会发生什么？

把所有词的行同时重排，用置换矩阵 $R$ 表示。未加入位置编码、掩码和随机失活时，$Q,K,V$ 依次变为 $RQ,RK,RV$。分数变成 $RSR^\top$，每行内的指数和不随列重排而改变，因此权重变为 $RPR^\top$。

$$
O'=(RPR^\top)(RV)=RPV=RO
$$

这种“输入换顺序，输出跟着换顺序”的性质叫置换等变。三角掩码绑定的是位置的先后关系，任意重排行后再套同一张三角掩码，一般会改变能够读取的词，结论随之失效。

<!-- widget:questions -->

先在网页上完成 `solve(q, k, v, causal)`，练习稳定归一化和掩码。再打开配套包里的 `labs/unit/attention.py`，从输入开始手写三个投影和前向计算。网页样例通过后，试着不看答案重新实现一遍。

想复核上面的八个权重梯度，运行 `python -m labs.gradients attention`，把 `Q2` 行与手算的负数对照。若把求导对象换成第一行输出，哪些坐标会变？[三种核对办法](https://iur33.github.io/dl-posttraining-handbook/#setup/gradients)解释了各列的含义。

<!-- widget:actions -->

> 单头注意力有两次关键的求和。第一次沿特征求和，决定词与词有多匹配。第二次沿位置求和，决定每个查询读回什么内容。下一节让多个头各自计算权重。到 6.2 节，你还会给这里的查询和值投影加上低秩分支。

## 参考与阅读建议 {#sources}

- [Vaswani 等，Attention Is All You Need，§3.2.1–3.2.3](https://arxiv.org/pdf/1706.03762#page=4) 给出了缩放点积、方差动机与解码器掩码。本节补出逐分量的反向传播。
- [Harvard NLP，The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) 展示了打分、遮挡、归一化和取值的代码顺序。这里单独保留一个注意力头，去掉随机失活以便手算。
- [斯坦福 CS336，Assignment 1 实现接口](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/adapters.py) 将缩放点积和多头投影分开检查。本节参考这种拆法设计网页题和完整模块，测试数据独立编写。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用于核对存储方向、掩码语义及单元测试的参照输出。

句子、热力图、手算数字均为教学示例，图中的权重没有从真实语言模型中提取。

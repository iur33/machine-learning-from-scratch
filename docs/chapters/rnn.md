# 3.2　RNN 与随时间反向传播

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 3 章　空间与序列模型](../../README.md#chapter-3)　·　[代码](#code-rnn)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#rnn)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#rnn/ide)

建议先读　[2.2 反向传播与计算图](bp.md)

<details>
<summary>本节目录</summary>

- [01　把历史交给下一步](#state)
- [02　先算一个没新输入的时刻](#two)
- [03　哪些时刻会产生损失](#loss)
- [04　时间反传为什么多加一项](#bptt)
- [05　用同一组数字算回去](#manual)
- [06　长距离梯度为什么容易消失或放大](#long)
- [07　手写循环，区分共享与累加](#code)
- [08　最后一项能不能告诉第一项该怎么改](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

“这部电影好看”和“这部电影并不好看”最后两个字相同，前面的信息却改变了含义。怎样让网络读到最后一个词时还记得前面的否定？先把历史压进一个数，后续六步都不再给新输入，看这个数能留下多少。

<a name="state"></a>

## 把历史交给下一步

把三步画在纸上，$`H_0\to H_1\to H_2\to H_3`$。每个箭头都读一份新输入，使用同一套 U、W、b。先只算前两步，再给第三步填数。

每个词先换成 D 个数，第 t 步收集 B 个句子的这些数。`tanh` 逐格压到负 1 和 1 之间，输入绝对值很大时变化很慢。

全连接层分别处理每一行，行与行之间没有天然的先后关系。循环神经网络（RNN）每读到一项，就把新输入和旧的隐藏状态组合起来。隐藏状态可以理解为到目前为止对上下文的压缩表示。若初始状态固定，调换输入顺序一般会改变最终状态。

本节采用行样本。设批大小为 $`B`$、时间长度为 $`T`$，每步输入宽度 $`D`$、隐藏宽度 $`H`$、输出类别数 $`C`$。把 $`X\in\mathbb R^{B\times T\times D}`$ 的第 $`t`$ 片记作 $`X_t`$。

全 1 列有 B 行，乘偏置行得到 B 份副本。当前输入有 D 个特征，旧状态有 H 个，分别乘 `[D,H]` 和 `[H,H]` 才能相加。

```math
A_t=X_tU+H_{t-1}W+\mathbf1 b^\top,\qquad
H_t=\tanh A_t,
```
```math
O_t=H_tV+\mathbf1 c^\top,\qquad
P_t={\mathrm{softmax}}(O_t).
```

| 量 | 形状 | 做什么 |
|---|---|---|
| $`X_t,U`$ | $`[B,D],[D,H]`$ | 把当前输入送到隐藏空间 |
| $`H_{t-1},W`$ | $`[B,H],[H,H]`$ | 让旧状态参与本步 |
| $`b,H_t`$ | $`[H],[B,H]`$ | 每行加同一偏置，再逐项饱和 |
| $`V,c`$ | $`[H,C],[C]`$ | 读出类别分数 |
| $`P_t`$ | $`[B,C]`$ | 给定已读前缀的类别分布 |

把这个结构沿时间展开，就得到连续的 $`T`$ 个计算块。每个时间点用相同的 $`U,W,b,V,c`$。序列长度翻倍时，参数量 $`DH+H^2+H+HC+C`$ 不变，计算步数和完整反传所需的中间状态会增加。若看到教材写成 $`Wh_{t-1}+Ux_t+b`$，它把一个样本放在列里，权重方向与这里相反。

<a name="two"></a>

## 先算一个没新输入的时刻

令 $`B=D=H=1`$，暂时只看状态。取 $`h_0=0,u=1,w=0.5,b=0`$，依次读到 1 和 0。

```math
a_1=1,\qquad h_1=\tanh1\approx0.761594,
```
```math
a_2=0+0.5h_1\approx0.380797,\qquad
h_2=\tanh a_2\approx0.363399.
```

第二步新输入为 0，隐藏状态却保留了部分历史。如果调换输入顺序，第一次仍为 0，第二次变成 $`\tanh1\approx0.761594`$。若把 $`w`$ 设成 0，两个时间点就失去了通过状态交流的那条边。若后面不再有新输入，只靠这条边，状态能保留多久？

<a name="loss"></a>

## 哪些时刻会产生损失

做整句情绪分类时，可以只用最后一个有效状态产生一个预测。做逐位置类别预测时，每个有效位置都有自己的标签，例如根据当前前缀预测下一词。固定输入后，$`P_t`$ 给出该位置的离散条件概率。记有效指示量为 $`M_{it}`$，有效总数为 $`n=\sum_{i,t}M_{it}\gt{}0`$。平均负对数似然为

```math
L=-\frac1n\sum_{i,t}M_{it}\log P_{it,y_{it}}.
```

每个位置对分数的直接梯度为 $`E_{it}=M_{it}(P_{it}-Y_{it})/n`$，其中 $`Y_{it}`$ 是独热向量。当前位置如果没有监督标签，直接梯度是 0。它的状态仍可能影响后面的预测，所以对该状态的总梯度未必为 0。这里与 [SFT 的提示词掩码](sft.md) 有相同的区别。

$`i`$ 选样本，$`y_{it}`$ 选真类，$`M_{it}`$ 为 1 才计入损失。平均时除以有效位置总数，若总数为零应先跳过或报错。

<a name="bptt"></a>

## 时间反传为什么多加一项

随时间反向传播（BPTT）就是对展开后的网络做 [BP](bp.md)。一个隐藏状态 $`H_t`$ 被使用两次，一次进入当前输出 $`O_t`$，另一次进入 $`A_{t+1}`$。令 $`D_t=\partial L/\partial A_t`$，并约定 $`D_{T+1}=0`$。从右往左走，先加两条支路，再乘 $`\tanh`$ 的局部导数。

$`G_t=\partial L/\partial H_t`$ 要收两路梯度。标量关系 $`B=HW`$ 给出 $`\partial L/\partial H=(\partial L/\partial B)W`$，行向量时把 W 换成转置，才能从下一步回到当前步。

```math
G_t=E_tV^\top+D_{t+1}W^\top,\qquad
D_t=G_t\odot(1-H_t^2).
```

第一项是 $`[B,C][C,H]`$，第二项是 $`[B,H][H,H]`$，结果都是 $`[B,H]`$。若只在末步监督，早期状态的梯度就全靠第二项。若误写成 $`H_{t+1}`$ 的梯度直接乘 $`W^\top`$，会漏掉从 $`H_{t+1}`$ 到 $`A_{t+1}`$ 的激活导数。

每个时间点都用同一份权重，前向用了几次，反向就汇总几份贡献。

```math
\nabla_U L=\sum_t X_t^\top D_t,\qquad
\nabla_W L=\sum_t H_{t-1}^\top D_t,
```
```math
\nabla_b L=\sum_t D_t^\top\mathbf1,\qquad
\nabla_V L=\sum_t H_t^\top E_t,\qquad
\nabla_c L=\sum_t E_t^\top\mathbf1.
```

注意 $`W`$ 的梯度用的是前一时刻状态。它当时乘的就是 $`H_{t-1}`$。输入只在对应时刻直接使用，所以 $`\nabla_{X_t}L=D_tU^\top`$，$`\nabla_{H_0}L=D_1W^\top`$。

$`X_t^\top D_t`$ 用 `[D,B] @ [B,H]` 汇总一个时刻的参数贡献。$`D_tU^\top`$ 保留 B 行，给每条输入单独传梯度。`da.sum(0)` 跨批次加偏置梯度。初态没有第零步输出支路。

<a name="manual"></a>

## 用同一组数字算回去

先绕过输出层，只看第二步状态。对两步状态的直接梯度分别是 0 和 1。第一步仍会收到从第二步传来的间接贡献。

为了单独检查循环路径，取一个标量探针 $`L=h_2`$，它只是用来求导的输出，末步上游等于 1。代入前面的两步网络，

```math
D_2=1-h_2^2\approx0.867941,
```
```math
D_1=0.5D_2(1-h_1^2)\approx0.182256.
```

```math
\frac{\partial L}{\partial u}=1D_1+0D_2\approx0.182256,\qquad
\frac{\partial L}{\partial w}=0D_1+h_1D_2\approx0.661019.
```

偏置梯度为 $`D_1+D_2\approx1.050197`$。第二次输入为零，当前时刻对 $`u`$ 的直接贡献为零，第一次对 $`u`$ 的贡献仍然存在。若在两步之间错误地切断状态梯度，$`h_2`$ 前向数值不会变，$`u`$ 的梯度却会从 0.182256 变成 0。

<a name="long"></a>

## 长距离梯度为什么容易消失或放大

只看一条标量状态链，固定每个输入，有

```math
\frac{\partial h_T}{\partial h_0}
=\prod_{t=1}^{T}w(1-h_t^2).
```

现在把前面一句话留下的信息简化为一个数 $`h_0=0.2`$。后面六步的新输入和偏置都设为 0，循环权重 $`w=0.5`$。第一步先乘 0.5，再取双曲正切，得到 $`h_1=\tanh(0.1)\approx0.0997`$。第二步同样算，$`h_2\approx0.0498`$。

横轴的 0 是起点，6 是第六次更新。切到“对初值的导数”后，第 0 格变成 1，因为初值对自己的导数就是 1。第 1 格约为 $`0.5(1-0.0997^2)=0.495`$，往后每一步都要再乘一个局部导数。

<!-- book:widget:rnn -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/rnn-1.png">
  <img src="../images/figures/rnn-1.png" width="100%" alt="图 3.2-1　六次循环后的状态与导数">
</picture>

**图 3.2-1　六次循环后的状态与导数。** 后续输入固定为零，循环权重为 0.5。初始状态 0.2 经过六次更新后只剩约 0.003。图下方的 0.01542 是末状态对初始状态的导数，和状态值是两个量。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#rnn/long)
<!-- /book -->

如果把初值稍微增加 0.001，第六步的状态预计会增加约 $`0.001\times0.01542`$。把循环权重改成 $`-0.5`$，状态则会交替变号，因为每次都乘上了一个负数，而 $`\tanh`$ 保留输入的正负号。

当 $`w=0.5`$，绝对值至多是 $`0.5^T`$。20 步后不到百万分之一。若 $`w=1.5`$、初值与后续输入全零、偏置也为零，状态始终是零，局部导数却是 1.5，20 步后为 $`1.5^{20}\approx3325`$。所以状态值有界，梯度仍可能爆炸。若初值离开零点，$`\tanh`$ 饱和又会把导数压回去。图里只走六步。把 $`w`$ 固定在 1.5，初值取 0 时，导数应为 $`1.5^6\approx11.39`$。再改成初值 1，比较这两个导数。

标量链 $`\partial h_T/\partial h_0=\prod_{t=1}^T\partial h_t/\partial h_{t-1}`$。若每步都乘 0.5，十步只剩 $`1/1024`$。若都乘 2，就放大到 1024。

多维情形是一串局部雅可比的乘积。用矩阵范数乘积可以给出上界。一个很大的上界不足以证明实际方向一定被放大。梯度裁剪可以限制当步范数，无法恢复已经丢失的远处信息。截断 BPTT 则把长序列分片，保留隐藏状态的数值，在片段边界切断求导路径，用较少内存换取较短的学习跨度。

多维的单步导数是一张雅可比表。截断反传是在边界保留状态的数值、切掉更早的求导路径，裁剪则只限制已经算出的梯度大小。

<a name="code"></a>

## 手写循环，区分共享与累加

<!-- book:code:rnn -->
<a name="code-rnn"></a>

[查看源文件 `rnn.py`](../../labs/solutions/rnn.py)

```python
"""3.2 单层 tanh RNN，时间轴在第 2 维，时间从左至右。"""
import torch


def forward(x,h0,u,w,b):
    """x[B,T,D]，h0[B,H]，u[D,H]，w[H,H]，b[H]。返回所有更新后的状态 [B,T,H]。"""
    h=h0
    rows=[]
    for xt in x.unbind(1):
        h=torch.tanh(xt@u+h@w+b)
        rows.append(h)
    return torch.stack(rows,dim=1)


def bptt(x,h0,u,w,b,grad):
    """grad[B,T,H] 是损失直接作用在各步输出的梯度。手推 dX、dh0、dU、dW、db 并依次返回。"""
    states=forward(x,h0,u,w,b)
    dx,du,dw,db=[torch.zeros_like(a) for a in (x,u,w,b)]
    future=torch.zeros_like(h0)
    for t in reversed(range(x.size(1))):
        prev=h0 if t==0 else states[:,t-1]
        da=(grad[:,t]+future)*(1-states[:,t].square())
        du+=x[:,t].T@da
        dw+=prev.T@da
        db+=da.sum(0)
        dx[:,t]=da@u.T
        future=da@w.T
    return dx,future,du,dw,db
```

**预期输出 · 仅定义，不打印**

两条序列各有 3 步，隐藏状态宽度为 4。forward 返回 [2,3,4]，保留了每一步更新后的状态。
<!-- /book -->

`unbind(1)` 沿时间拆出 $`T`$ 个 $`[B,D]`$ 输入，`stack(...,dim=1)` 把每步的结果放回 $`[B,T,H]`$。`grad[:,t]` 对应上面的直接梯度 $`E_tV^\top`$，调用者已经把输出层处理完。`future` 从未来接收一次、向过去送一次。`dw` 要累加，`future` 要覆盖，因为变量含义随当前时间点移动。

代码只实现循环体。`grad[:, t]` 给当前步的直接贡献，反向循环里还要加未来传回的那份，再乘 `1-h*h` 得到激活前梯度。

`x[:, t]` 固定时间，形状从 `[B,T,D]` 变 `[B,D]`。若状态列表首项是初态，索引 t 对应本步之前，t+1 才是更新之后。

这里假设长度一致。若批内序列有右填充，取最后一个有效状态时要用实际长度索引，或用打包序列等方式跳过无效步。仅把输入补成零仍会执行 $`H_{t-1}W+b`$，隐藏状态不会自动保持原样。

短句右侧补零之后，旧状态和偏置仍会驱动更新。要取真实末状态，可以在填充处保留旧值，或按各句实际长度取最后一个有效位置。

<a name="practice"></a>

## 最后一项能不能告诉第一项该怎么改

网页先按时间顺序计算所有状态。然后把手算探针从 $`h_2`$ 改成 $`h_1+h_2`$，新的 $`D_1`$ 应为 $`(1+0.5D_2)(1-h_1^2)`$。多出来的 1 就是第一步自己的监督。

令 $`h_0=1,h_t=wh_{t-1},w=2,L=h_2`$。两次直接使用 w 各贡献 2，总梯度 4。先在没有激活的版本算通，再给每步乘上激活斜率。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 第二步外部输入为零，隐藏状态是否一定归零？**

- A. 一定
- B. 不一定，旧状态与偏置仍然参与
- C. 只由序列长度决定

<details>
<summary>核对答案与理由</summary>

**B**　h₂ 还接收 h₁W+b。输入为零无法自动清空状态。

</details>

**2. 只监督末步，早期时刻的直接损失为零。为什么还有梯度？**

- A. 后续状态会依赖早期状态
- B. 每步都有一个没有写出的标签
- C. 梯度被平均分到所有时刻

<details>
<summary>核对答案与理由</summary>

**A**　BPTT 把未来通过循环边送回的梯度加到当前直接项。

</details>

**3. 标量 tanh RNN 的初始状态、输入和偏置全零，循环权重为 1.5。六步后状态和初值导数是什么？**

- A. 都是零
- B. 都是 1.5
- C. 状态为零，导数约 11.39

<details>
<summary>核对答案与理由</summary>

**C**　每步 tanh 在零点的导数为 1，再乘 1.5。六次连乘得到 11.390625。

</details>
<!-- /book -->

完成 `labs/unit/rnn.py`，运行 `python -m labs.check rnn`。测试会比较不同序列长度下的状态和五份梯度。下一节保留时间顺序，换一条更容易让旧信息通过的路径。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-rnn"></a>

#### 标量循环单元

xs 是按时间排列的输入序列。初始隐藏状态为 0，输入权重 u、递归权重 w 和偏置 b 均为标量。使用 tanh，按时间返回全部隐藏状态。

- xs · 按时间排列的标量输入
- u · 当前输入的权重
- w · 上一隐藏态的权重
- b · 偏置

与序列等长的隐藏状态列表。

```python
import math

def solve(xs, u, w, b):
    # 每个时间步读取旧的 h，再更新它。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#rnn/ide/rnn)

**输入消失后**

输入　`[[1,0],1,0.5,0]`

输出　`[0.761594156,0.363399484]`

每个时间步读取旧的 h，再更新它。

<details>
<summary>逐步提示</summary>

1. 每个时间步读取旧的 h，再更新它。
2. tanh 作用于输入、循环项和偏置的总和。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**输入消失后**

```json
{"input":[[1,0],1,0.5,0],"expected":[0.761594156,0.363399484]}
```

每个时间步读取旧的 h，再更新它。

**零输入与零偏置**

```json
{"input":[[0,0],2,1,0],"expected":[0,0]}
```

tanh 作用于输入、循环项和偏置的总和。

**不依赖历史**

```json
{"input":[[1,-1],1,0,1],"expected":[0.96402758,0]}
```

tanh 作用于输入、循环项和偏置的总和。

**反向影响**

```json
{"input":[[1,0,0],1,-1,0],"expected":[0.761594156,-0.642014992,0.566269976]}
```

负循环系数让状态变号。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(xs, u, w, b):
    h, out = 0, []
    for x in xs:
        h = math.tanh(u*x + w*h + b)
        out.append(h)
    return out
```

</details>

**完整手写任务**　补全 [labs/unit/rnn.py](../../labs/unit/rnn.py)，从 仓库或练习包根目录运行 `python -m labs.check rnn`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》BPTT](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) 用于时间展开、共享权重和截断反传。本节将分支梯度落实到行样本矩阵。
- [Pascanu、Mikolov 与 Bengio](https://proceedings.mlr.press/v28/pascanu13.html) 分析长路径的消失、爆炸和梯度裁剪。图中零状态例子用于区分数值和导数。
- [PyTorch RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) 用于对照输入布局、两个偏置和全序列输出。测试把两份偏置相加来匹配手写形式。

<!-- book:footer -->
---

← 上一节 [3.1 卷积、池化与残差](cnn.md)　·　[全书目录](../../README.md#contents)　·　下一节 [3.3 LSTM 与 GRU](gates.md) →
<!-- /book -->

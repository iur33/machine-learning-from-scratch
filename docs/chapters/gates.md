# 3.3　LSTM、GRU 与长程依赖

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 3 章　空间与序列模型](../../README.md#chapter-3)　·　[代码](#code-gates)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#gates)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#gates/ide)

建议先读　[3.2 RNN 与时间反传](rnn.md)

<details>
<summary>本节目录</summary>

- [01　从反复覆盖到保留一部分旧值](#gates)
- [02　两个时刻，区分保存与读出](#example)
- [03　遗忘门连乘究竟保证了什么](#gradient)
- [04　GRU 如何少保留一份状态](#gru)
- [05　一个能查出实现差异的两维例子](#order)
- [06　对照真正的 Cell 实现](#code)
- [07　为什么还要学注意力](#next)
- [08　检查你传递的是哪份状态](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

一句话的前半句交代了人名，后半句用一个“他”来指代。网络能不能先把人名留下，等真正需要时再读取？长短期记忆网络（LSTM）把记忆的保留、写入和读出分开。同样是读到句尾才用的信息，每步留下九成，经过一百步还剩多少？

<a name="gates"></a>

## 从反复覆盖到保留一部分旧值

普通 RNN 每次都让旧状态经过权重和非线性变换。如果希望一段信息直接通过，可让下一个记忆等于“留下来的旧值”加上“决定写入的新值”。把每个控制比例叫门。比例由当前输入和上一步隐藏状态求出，不需要人工给每一步指定动作。

采用行样本约定。$`X_t\in\mathbb R^{B\times D}`$ 是当前输入，$`H_{t-1},C_{t-1}\in\mathbb R^{B\times H}`$ 分别是上一时刻的对外状态和内部记忆。先沿特征轴拼接 $`S_t=[X_t,H_{t-1}]`$，宽度为 $`D+H`$。标准无窥孔连接的 LSTM 可以写成

把记忆 C 和输出 H 分两行画。上行先保留旧记忆，再加候选写入量。下行把新记忆过 tanh，再由输出门决定本步公开多少。

输入和旧状态横向拼接，权重上下叠放。块乘法给 $`[X,H][W_x;W_h]=XW_x+HW_h`$，两边最后再加相同偏置。

```math
\begin{bmatrix}X_t&H_{t-1}\end{bmatrix}\begin{bmatrix}W_x\\[0pt]
W_h\end{bmatrix}=X_tW_x+H_{t-1}W_h.
```

```math
F_t=\sigma(S_tW_f+b_f),\qquad
I_t=\sigma(S_tW_i+b_i),
```
```math
G_t=\tanh(S_tW_g+b_g),\qquad
O_t=\sigma(S_tW_o+b_o).
```

各矩阵大小都是 $`(D+H)\times H`$，偏置按行广播，四个结果都是 $`B\times H`$。遗忘门 $`F`$ 决定保留多少旧记忆，输入门 $`I`$ 决定写入多少候选 $`G`$，输出门 $`O`$ 决定暴露多少记忆。门通过 Sigmoid 落在 0 与 1 之间，候选通过 $`\tanh`$ 可以为负。这里的门是确定的连续系数，通常不会抛硬币决定通过与否。

```math
\boxed{C_t=F_t\odot C_{t-1}+I_t\odot G_t},\qquad
H_t=O_t\odot\tanh C_t.
```

$`F`$ 和 $`I`$ 在这个版本中可以同时接近 1，也可以同时很小。它们的和不需要等于 1。因此内部记忆不一定落在 $`[-1,1]`$。输出状态则经过 $`\tanh`$ 与输出门，绝对值不超过 1。

<a name="example"></a>

## 两个时刻，区分保存与读出

只取一个坐标，给定 $`c_0=2`$。为了方便计算，下表用 0 和 1 表示理想的完全关闭与完全打开。有限分数的 Sigmoid 一般只能逼近这两个端点。

| 时间 | $`f`$ | $`i`$ | 候选 $`g`$ | $`o`$ | 记忆 $`c`$ | 输出 $`h`$ |
|---|---:|---:|---:|---:|---|---|
| 1 | 0.5 | 0 | 0 | 0 | $`0.5\times2=1`$ | 0 |
| 2 | 0.25 | 1 | 0.75 | 0.5 | $`0.25+0.75=1`$ | $`0.5\tanh1\approx0.3808`$ |

第一步输出为 0，内部记忆仍为 1。若你在程序里只把 $`h_1`$ 传给下一步，第二步丢掉了 0.25 的旧信息。现在把 $`c_0`$ 增加 0.1，并假设两时刻门和候选都不变，$`c_1`$ 增加 0.05，$`c_2`$ 增加 0.0125。沿记忆直连路径传递的导数为 $`0.5\times0.25=0.125`$。

<a name="gradient"></a>

## 遗忘门连乘究竟保证了什么

把各时刻的门和候选临时看成常数，沿同一个坐标展开前两步。

```math
c_2=f_2f_1c_0+f_2i_1g_1+i_2g_2,
\qquad
\left.\frac{\partial c_T}{\partial c_0}\right|_{\rm direct}
=\prod_{t=1}^T f_t.
```

刚才两步的保留比例各不相同。现在把每一步都固定为 0.9，只追踪旧记忆中那一点改动。它经过一步剩 0.9 倍，经过两步剩 0.81 倍，经过六步就剩 $`0.9^6=0.531441`$ 倍。

横轴是已经走过的步数，纵轴是这点改动还剩下的比例。把时间跨度从 6 拉到 100，先看曲线相对最初高度的一半落在哪里。

<!-- book:widget:memorypath -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/gates-1.png">
  <img src="../images/figures/gates-1.png" width="100%" alt="图 3.3-1　沿 LSTM 的记忆直连路径传递梯度">
</picture>

**图 3.3-1　沿 LSTM 的记忆直连路径传递梯度。** 把遗忘门固定为 0.9，连续六次相乘约为 0.531。曲线只跟踪这条直连路径，完整求导还要把门和候选状态的变化算进去。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#gates/gradient)
<!-- /book -->

到第七步，$`0.9^7\approx0.478`$，已经不到一半。图中忽略了新写入的信息，所以纵轴不代表记忆本身的数值。

普通 RNN 的记忆路径还要经过每步的 $`\tanh`$ 和循环权重。LSTM 额外提供一条由遗忘门控制的加法路径，门接近 1 时，信息可以保存较久。若 100 步每次都保留 90%，总比例只有 $`0.9^{100}\approx0.0000266`$。若每次保留 99%，总比例为 $`0.99^{100}\approx0.366`$。想留一半，固定系数需要达到 $`0.5^{1/100}\approx0.9931`$。

这是**直接路径**的导数。通常 $`c_{t-1}`$ 还影响 $`h_{t-1}`$，继而影响本步的遗忘门、输入门和候选。从 $`c_{t-1}`$ 到 $`c_t`$ 的完整总导数还要累加这些间接项。如果只看输出，$`\partial h_t/\partial c_t`$ 的直接部分为 $`o_t(1-\tanh^2c_t)`$，过大的记忆也会让读出路径饱和。不能把上面的乘积当成整个网络梯度的保证。

先固定各门，旧记忆沿直连路径对新记忆的导数就是遗忘门。若门还依赖旧状态，完整导数另含经过门和候选值的路径。

<a name="gru"></a>

## GRU 如何少保留一份状态

门控循环单元（GRU）只保存一份 $`H_t`$。重置门 $`R`$ 控制旧信息有多少参与候选计算，更新门 $`Z`$ 在新旧两份内容之间分配权重。这里规定 $`Z`$ 越大越保留旧值。

```math
R_t=\sigma(X_tU_r+H_{t-1}W_r+b_r),\qquad
Z_t=\sigma(X_tU_z+H_{t-1}W_z+b_z).
```

先看一种常见的候选写法，先筛旧状态，再混合隐藏坐标。

```math
N_t=\tanh(X_tU_n+(R_t\odot H_{t-1})W_n+b_n),
```
```math
H_t=Z_t\odot H_{t-1}+(1-Z_t)\odot N_t.
```

若旧状态为 0.8，候选为 $`-0.4`$，更新门为 0.75，新状态为 $`0.75(0.8)+0.25(-0.4)=0.5`$。有的资料用 $`Z`$ 表示写入比例，于是新旧项前的 $`Z`$ 与 $`1-Z`$ 会对调。用 $`Z`$ 趋向 1 的极限就能检查自己采用的约定。

| 对照 | LSTM | GRU，本节约定 |
|---|---|---|
| 跨时刻传递 | $`H,C`$ 两份 | $`H`$ 一份 |
| 线性投影组数 | 4 | 3 |
| 保留与写入 | 分别控制 | 两项系数互补 |
| 同样输入与隐藏宽度，忽略偏置 | $`4H(D+H)`$ | $`3H(D+H)`$ |

参数更少并不能直接推出任务效果更好、训练速度更快或长期记忆等价。实现是否合并矩阵乘法、序列长度和具体任务都会影响结果。

按更新门 Z 保留旧状态的约定，Z 为 1 就照抄旧值。Z 和重置门 R 都为零时，候选不读取旧状态，直接用输入侧的候选覆盖。

<a name="order"></a>

## 一个能查出实现差异的两维例子

PyTorch 的 GRU 将隐藏状态投影之后再乘重置门。若把输入侧与隐藏侧偏置分开，它的候选为

```math
N_t=\tanh(X_tU_n+b_{\rm in}
+R_t\odot(H_{t-1}W_n+b_{\rm hn})).
```

先忽略输入与偏置。令 $`h=[1,2]`$，$`r=[0.2,0.8]`$，矩阵 $`W`$ 交换两个坐标。

```math
W=\begin{bmatrix}0&1\\1&0\end{bmatrix},\qquad
(r\odot h)W=[1.6,0.2],\qquad
r\odot(hW)=[0.4,0.8].
```

先乘门，0.2 跟着第一个输入一起换到了第二个坐标。后乘门，0.2 作用在交换后的第一个位置。两者一般不同。只测没有偏置的标量或对角矩阵，可能完全看不出问题。

先门控得 $`(0.2,1.6)`$，先投影得 $`(2,1)`$，下一步分别交换坐标和逐项乘门值。PyTorch 的候选隐藏偏置也在重置门内，不能随意与输入偏置合并。

<a name="code"></a>

## 对照真正的 Cell 实现

<!-- book:code:gates -->
<a name="code-gates"></a>

[查看源文件 `gates.py`](../../labs/solutions/gates.py)

```python
"""3.3 对齐 PyTorch 的门顺序与权重存储方向 [门数×H,输入宽度]。"""
import torch


def lstm(x,h,c,wi,wh,bi,bh):
    """x[B,D]，h 和 c 均为 [B,H]。四组门按 i、f、g、o 排列。返回新 h 与新 c。"""
    i,f,g,o=(x@wi.T + bi + h@wh.T + bh).chunk(4,dim=-1)
    new_c=f.sigmoid()*c + i.sigmoid()*g.tanh()
    return o.sigmoid()*new_c.tanh(),new_c


def gru(x,h,wi,wh,bi,bh):
    """按 PyTorch GRUCell 的 r、z、n 顺序。重置门乘在隐藏态线性投影之后。返回新 h。"""
    xr,xz,xn=(x@wi.T+bi).chunk(3,-1)
    hr,hz,hn=(h@wh.T+bh).chunk(3,-1)
    r=(xr+hr).sigmoid()
    z=(xz+hz).sigmoid()
    n=(xn+r*hn).tanh()
    return z*h+(1-z)*n


def memory(f):
    """给定遗忘门数值 [B,T,H]，其他通路固定，只返回直接路径系数 [B,H]。"""
    return f.prod(dim=1)
```

**预期输出 · 仅定义，不打印**

同一个记忆分量连续两步的遗忘门值为 0.8 和 0.5。memory 返回的直接路径系数为 0.4，表示原记忆经这条路径保留了 40%。
<!-- /book -->

`Cell` 表示只走一个时间步的单元。练习接收 PyTorch 的原始参数。LSTM 四组输入权重竖着叠在一起成为 $`[4H,D]`$，隐藏权重为 $`[4H,H]`$，两组偏置分别为 $`[4H]`$。前向先做两次右乘转置，得到 $`[B,4H]`$，再按 `i,f,g,o` 切成四组。公式介绍时先讲遗忘门，库存储顺序却把输入门放在第一段。

取 B 为 2、D 为 3、H 为 2。按库的行存权重，四块 `[2,3]` 叠成 `[8,3]`，输入乘其转置得 `[2,8]`，每两列是一组门或候选。

GRU 的顺序为 `r,z,n`。前两组可将输入项与隐藏项合并再过 Sigmoid。候选的两项必须先分开，确保重置门只乘隐藏投影及其偏置。测试会给所有权重和偏置不同的值，同时比较输出、输入梯度和参数梯度。

`dim=-1` 指最后一轴，`chunk(4,-1)` 在这里把 8 列分成四份。LSTM 按输入、遗忘、候选、输出拆，GRU 按重置、更新、候选拆。

这一题先独立实现前向。保持张量运算可导，不用 `item()` 把中间量变成 Python 数，便可让自动求导核对输入和参数的梯度。

<a name="next"></a>

## 为什么还要学注意力

假设第一个词承载答案所需信息，直到第 100 个词才用。即使每个门都学得很好，循环状态也要一步步从第一个位置更新到第 100 个位置。训练时已知整个输入序列，相邻状态仍相互依赖。标准全局自注意力让第 100 个位置直接给允许看到的第一个位置分配权重，并且可以并行计算已知序列中许多位置的查询。代价是朴素注意力要处理平方数量的位置对。

T 个位置各看 T 个候选，共 $`T^2`$ 对。循环网络每步等旧状态，注意力同层的查询可以一起计算，代价是需要处理这些配对。

这没有消除自回归生成的先后依赖。下一个词必须等当前词选出才成为已知输入。后面会在 [自注意力](attention.md) 讨论信息怎样跨位置流动，在 [KV Cache](cache.md) 讨论生成时什么能够复用。

<a name="practice"></a>

## 检查你传递的是哪份状态

把两步例子中的输出门都设成 0，其他数字保持不变。写出最后的 $`c,h`$ 和直接路径系数。再用上面的交换矩阵构造一个 GRU 反例，解释“对齐公式”和“对齐框架”为什么需要先统一重置门的位置。

题目里的 a 对应正文的候选值 g。再取 $`h=(1,2),r=(0.2,0.8)`$，让投影交换两个坐标，先门控得到的最终结果为 $`(1.6,0.2)`$，后门控为 $`(0.4,0.8)`$。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 第一步输出门关闭，c₁ 是否一定为零？**

- A. 一定
- B. 不一定，输出门负责读出
- C. 只看遗忘门就能判断

<details>
<summary>核对答案与理由</summary>

**B**　内部记忆由遗忘、写入和候选决定。输出为 0 仍可保留非零记忆。

</details>

**2. 固定门与候选，两步遗忘系数为 0.5 和 0.25。直接路径导数为多少？**

- A. 0.125
- B. 0.75
- C. 0.25

<details>
<summary>核对答案与理由</summary>

**A**　沿同一条记忆边连乘。若门也随原记忆变化，还要加间接路径。

</details>

**3. 要检验先乘重置门与投影后乘门的差异，最合适的是？**

- A. 无偏置的标量
- B. 无偏置的单位矩阵
- C. 交换两个坐标的矩阵与不相等的门

<details>
<summary>核对答案与理由</summary>

**C**　两个坐标被混合，且各自缩放不同，先缩放与后缩放通常不再等价。

</details>
<!-- /book -->

网页题先用给定门值更新 LSTM。然后在 `labs/unit/gates.py` 从原始权重写出两个单元，执行 `python -m labs.check gates`。通过后，带着“怎样不经过中间 99 个状态直接读到第一个位置”这个问题进入下一章。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-gates"></a>

#### LSTM 的直接记忆路径

每一步已经给出遗忘门 f、输入门 i、候选内容 a、输出门 o，无需重复激活。初始记忆为 c0。返回最后记忆 c、隐藏输出 h 和固定门值时 c 对 c0 的直接导数。

- c0 · 初始记忆
- f · 已激活的遗忘门
- i · 输入门
- a · 已经经过 tanh 的候选值
- o · 输出门

[最后的 c, 最后的 h, 直接路径导数]。

```python
import math

def solve(c0, f, i, a, o):
    # c = f*c + i*a，最后才由 o 与 tanh(c) 计算 h。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#gates/ide/gates)

**保留却不读**

输入　`[1,[1],[0],[0.5],[0]]`

输出　`[1,0,1]`

输出门关了仍可保留记忆。

<details>
<summary>逐步提示</summary>

1. c = f*c + i*a，最后才由 o 与 tanh(c) 计算 h。
2. 在固定门值与候选的条件下，每一步对上一步的局部导数为 f。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**保留却不读**

```json
{"input":[1,[1],[0],[0.5],[0]],"expected":[1,0,1]}
```

输出门关了仍可保留记忆。

**两步衰减加写入**

```json
{"input":[2,[0.5,0.25],[0,1],[0,0.75],[0.3,0.5]],"expected":[1,0.380797078,0.125]}
```

直接导数等于两个遗忘门之积。

**清空再写**

```json
{"input":[1,[0,1],[1,0.5],[-0.5,1],[1,1]],"expected":[0,0,0]}
```

第一步已切断初始记忆。

**负数记忆**

```json
{"input":[-2,[0.5],[0],[0],[1]],"expected":[-1,-0.761594156,0.5]}
```

先更新 c，再计算 tanh。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(c0, f, i, a, o):
    c, d = c0, 1
    for keep, write, value in zip(f,i,a):
        c = keep*c + write*value
        d *= keep
    return [c, o[-1]*math.tanh(c), d]
```

</details>

**完整手写任务**　补全 [labs/unit/gates.py](../../labs/unit/gates.py)，从 仓库或练习包根目录运行 `python -m labs.check gates`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》门控循环网络](https://d2l.ai/chapter_recurrent-modern/lstm.html) 用于 LSTM 的记忆状态、门和计算顺序。[Cho 等的编码器与解码器论文](https://arxiv.org/pdf/1406.1078) 提供早期 GRU 的候选构造。
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) 和 [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) 用于权重次序、额外偏置及重置门实现差异。这里用两维坐标交换构造可验算的反例。

<!-- book:footer -->
---

← 上一节 [3.2 RNN 与时间反传](rnn.md)　·　[全书目录](../../README.md#contents)　·　下一节 [4.1 Self-Attention](attention.md) →
<!-- /book -->

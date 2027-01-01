# 3.1　卷积、池化、感受野与残差

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 3 章　空间与序列模型](../../README.md#chapter-3)　·　[代码](#code-cnn)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#cnn)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#cnn/ide)

建议先读　[2.2 反向传播与计算图](bp.md)

<details>
<summary>本节目录</summary>

- [01　先约定核要不要翻转](#kernel)
- [02　从窗口起点推回输出形状](#shape)
- [03　最大池化会把梯度送到哪里](#pooling)
- [04　共享的核为什么收到很多份贡献](#backward)
- [05　多层叠起来，能看到多远](#field)
- [06　残差连接为什么能帮助回传](#skip)
- [07　用最小实现核对三个细节](#code)
- [08　换一个步幅独立算](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

假如一个探测器能找出图像左上角的边缘，移到右下角后能否继续用同一组权重？卷积神经网络（CNN）把局部窗口和参数共享写进结构里。只挪动窗口，保持里面的四个权重不变，就能算出整张输出表。

<a name="kernel"></a>

## 先约定核要不要翻转

取一个灰度图 $`X`$，只有一张二维像素表。把核 $`K`$ 放在左上角，盖住同样大小的一块区域。对应位置相乘再求和，得到一个输出值。每次移动的格子数叫步幅，有效卷积表示只计算能放下完整窗口的区域。

```math
X=\begin{bmatrix}1&2&0&3\\0&3&1&4\\2&1&4&1\\3&2&0&2\end{bmatrix},\qquad
K=\begin{bmatrix}1&0\\0&-1\end{bmatrix}.
```

本节采用 PyTorch `Conv2d` 的互相关约定，核方向保持不变。步幅为 1，无填充，行列从 0 开始。第 $`(i,j)`$ 项为

```math
Y_{ij}=\sum_{a=0}^{1}\sum_{b=0}^{1}X_{i+a,j+b}K_{ab}
=X_{ij}-X_{i+1,j+1}.
```

左上角为 $`1-3=-2`$，右移一格为 $`2-1=1`$，再右移为 $`0-4=-4`$。整张结果为

```math
Y=\begin{bmatrix}-2&1&-4\\-1&-1&0\\0&1&2\end{bmatrix}.
```

从第一个输出倒着找它读过的四格。左上角的输入窗口是第一行 $`[1,2]`$、第二行 $`[0,3]`$。四个乘积为 $`1,0,0,-3`$。再看右边相邻的输出，刚才右边的 2 和 3 变成新窗口的左列，同一像素在两个窗口里配到的系数可以不同。

<!-- book:widget:conv -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/cnn-1.png">
  <img src="../images/figures/cnn-1.png" width="100%" alt="图 3.1-1　二维互相关的第一个窗口">
</picture>

**图 3.1-1　二维互相关的第一个窗口。** 卷积核的两个非零系数分别是 1 和 −1。左上窗口只留下主对角线上的两个数，1 − 3 = −2。窗口右移一格，输出变成 2 − 1 = 1。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#cnn/kernel)
<!-- /book -->

严格的离散卷积会把核在两个空间轴上都翻转。这个核翻转后恰好是自己的相反数，第一项就变成 2。实际训练中两种参数化可以通过翻转可学习权重互相对应，但拿一份固定权重做题或对照程序时会得出不同数字。第一步先写清约定。

将左上为 1、右下为负 1 的核旋转半圈，左上变负 1，右下变 1。两种方向在同一窗口上恰好给出相反数，能用来检查有没有翻核。

<a name="shape"></a>

## 从窗口起点推回输出形状

两个输入通道、一个输出通道、核宽高均为 2 时，每个位置读两块四格窗口。分别乘两份核，八个乘积加在一起，最后只加一次偏置。

设某条轴原长为 $`H`$，两端各补 $`p`$ 个零，核有 $`k`$ 个采样点，核内相邻采样点相隔 $`d`$ 格，步幅为 $`s`$。核从第一点到最后一点跨 $`d(k-1)`$ 格，实际覆盖宽度为 $`k_{\rm eff}=d(k-1)+1`$。窗口起点能取 $`0,s,2s,\dots`$，最后一个起点不能超过 $`H+2p-k_{\rm eff}`$。

窗口起点是 $`0,s,2s,\ldots`$，最后一个不能超过 $`L+2p-k`$。最大步数向下取整，再为起点零加 1。间隔为 d 时，k 个点跨 $`d(k-1)+1`$ 格。

```math
H_{\rm out}=\left\lfloor\frac{H+2p-d(k-1)-1}{s}\right\rfloor+1.
```

要求至少放得下一个窗口。图里 $`H=4,k=2,d=1`$。无填充、步幅 1 得 3。步幅调成 2，合法起点只有 0 和 2，得到 2。每端再补一格，合法起点变成 0、2、4。若要用偶数宽度的核在步幅 1 保持尺寸，可能需要两端不对称填充。

| 标准二维卷积，分组数 1 | 形状 | 含义 |
|---|---|---|
| 输入 | $`[B,C_{\rm in},H,W]`$ | 每个样本有若干通道 |
| 权重 | $`[C_{\rm out},C_{\rm in},k_h,k_w]`$ | 每个输出通道读全部输入通道 |
| 偏置 | $`[C_{\rm out}]`$ | 同通道各位置共享 |
| 输出 | $`[B,C_{\rm out},H',W']`$ | 每个核给一张响应图 |

例如输入 RGB 三通道，想提取 16 种局部特征，核为 $`3\times3`$。带偏置共 $`16(3\times3\times3+1)=448`$ 个参数。换成更大的输入图，权重数仍是 448，窗口数和运算量却会增加。

<a name="pooling"></a>

## 最大池化会把梯度送到哪里

先对 $`Y`$ 取 ReLU，得到 $`A`$。再做 $`2\times2`$ 最大池化，步幅取 1，让窗口彼此重叠。每个窗口只输出其中最大的一项。

池化用一个数代表邻域，减少后续位置数。左下、右下的胜者在 (2,1)、(2,2)，各收 3 和 4。收到梯度的位置若都为正，乘 ReLU 的正值掩码便不再改变结果。

```math
A=\begin{bmatrix}0&1&0\\0&0&0\\0&1&2\end{bmatrix},\qquad
P=\begin{bmatrix}1&1\\1&2\end{bmatrix}.
```

设损失对池化输出的梯度为 $`G_P=\left[\begin{matrix}1\\3\end{matrix}\quad\begin{matrix}2\\4\end{matrix}\right]`$。左上和右上两个窗口的最大项都来自 $`A_{0,1}`$。它增加一点，两份输出会一起增加。因此反传到这个位置的是 $`1+2=3`$，覆盖写成最后一项 2 就丢了第一条路径。

```math
G_A=\begin{bmatrix}0&3&0\\0&0&0\\0&3&4\end{bmatrix}.
```

经过 ReLU 还要逐元素乘 $`\mathbf1[Y\gt{}0]`$，本例三个非零项都能通过。若有并列最大值，最大函数可能不可导。练习约定取行优先遇到的第一项。平均池化则把每份梯度平均分配给参与平均的格子，例如没有填充的四格窗口每格分到四分之一。

<a name="backward"></a>

## 共享的核为什么收到很多份贡献

每一处输出都用到相同的 $`K_{ab}`$。假设无填充、步幅 1，一处输出对该权重的导数是对应窗口的那个输入值。套用 [反向传播](bp.md) 的路径相加原则，

```math
\frac{\partial L}{\partial K_{ab}}
=\sum_{i,j}\frac{\partial L}{\partial Y_{ij}}X_{i+a,j+b}.
```

沿用上面的三个非零梯度，把三个输入小窗口分别乘上 3、3、4。左上核权重收到 $`3(2)+3(1)+4(4)=25`$。其他位置同理。

三块窗口从 (0,1)、(2,1)、(2,2) 开始。求核梯度时累加 `G[i,j] * X[i:i+2,j:j+2]`。求输入梯度则将 `G[i,j] * K` 加回同一窗口，重叠处要相加。

```math
\nabla_K L=
3\begin{bmatrix}2&0\\3&1\end{bmatrix}
+3\begin{bmatrix}1&4\\2&0\end{bmatrix}
+4\begin{bmatrix}4&1\\0&2\end{bmatrix}
=\begin{bmatrix}25&16\\15&11\end{bmatrix}.
```

前向核的两个零元素也能得到非零梯度。零权重会暂时切断对应的输入梯度，但只要那个位置的输入和上游信号不为零，权重本身仍有学习机会。

<a name="field"></a>

## 多层叠起来，能看到多远

一个输出在结构上可能受多大一片输入影响，叫理论感受野。为了容易数，先把图像压成一条线。设第 $`\ell`$ 层一个位置对应的原图覆盖宽度为 $`r_\ell`$，相邻输出在原图上中心相隔 $`j_\ell`$。初值 $`r_0=j_0=1`$。

第一层连续三个输出分别读原输入的 0 到 2、2 到 4、4 到 6。第二层把三者合起来，共覆盖 7 格。多看一个相邻输出，覆盖范围增加第一层步幅 2。

```math
r_\ell=r_{\ell-1}+(k_{\rm eff,\ell}-1)j_{\ell-1},\qquad
j_\ell=s_\ell j_{\ell-1}.
```

第一个窗口先覆盖前一层一个位置的全部范围，每多并入一个邻居，右端多伸出去一个中心间隔。两层核宽 3、步幅 1 后，宽度依次为 3 和 5。如果第一层步幅改为 2，第二层的中心间隔要按 2 算，最终宽度为 $`3+2\times2=7`$。边缘部分可能落在零填充上，真正影响它的原始格子会更少。理论上连通也不保证每个位置的实际影响一样大。

<a name="skip"></a>

## 残差连接为什么能帮助回传

深层网络里把若干层记为 $`F`$，假设输入输出同形。让块输出 $`y=x+F(x)`$，网络可以在保留输入的基础上学习改变量。在列向量记法下，若上游梯度为 $`g`$，

```math
\nabla_x L=(I+J_F)^\top g=g+J_F^\top g.
```

这给梯度增加一条恒等路径。若步幅或通道数变化，需要让捷径也经过适当的投影，此时捷径导数就随投影而变。

标量 $`y=x+f(x)`$ 对 x 的梯度为 $`g+gf'(x)`$。向量时把第二项换成 $`J_f^\top g`$，第一项仍直接传回 g。

把两个问题分开读。上半张图只数位置，数字 1 到 9 是位置编号。先选两层，从最下面的 4 朝上追，第二层的这个输出能看到输入的哪几个位置？

下半张图只算一条标量路径的导数。两层共用同一个层数设置。每层的支路导数取 0.2，保留跳连时一层传回 $`1+0.2=1.2`$ 倍，两层传回 $`1.2^2=1.44`$ 倍。取消跳连，结果变成 $`0.2^2=0.04`$。上面覆盖的格子数会跟着变吗？

<!-- book:widget:field -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/cnn-2.png">
  <img src="../images/figures/cnn-2.png" width="100%" alt="图 3.1-2　两层卷积把感受野从三个位置扩大到五个">
</picture>

**图 3.1-2　两层卷积把感受野从三个位置扩大到五个。** 上半图从第 2 层的位置 4 往上追，先经过 3、4、5，再覆盖输入的 2 到 6，一共五格。下半图单独算两层标量导数，保留跳连时为 1.2 × 1.2 = 1.44。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#cnn/skip)
<!-- /book -->

不会。核宽和层数都没变，支路仍能接触到那些位置。一个问题看能连到哪里，另一个问题看导数沿选定路径传回时有多大。

把层数改成 3。只有支路时导数乘积为 0.008，加上恒等项后为 1.728。再把支路导数改为 $`-1`$，恒等项被完全抵消。残差提供了一条直接路径，导数仍可能消失或放大。

<a name="code"></a>

## 用最小实现核对三个细节

<!-- book:code:cnn -->
<a name="code-cnn"></a>

[查看源文件 `cnn.py`](../../labs/solutions/cnn.py)

```python
"""3.1 单通道的互相关、池化以及跳连。"""
import torch


def corr2d(x,k,stride=1,pad=0):
    """二维输入与二维核。四周填 pad 圈零，等步幅互相关。不要调用 conv2d。"""
    if stride<1 or pad<0:
        raise ValueError("步幅应为正，填充不能为负")
    h,w=k.shape
    board=x.new_zeros(x.size(0)+2*pad,x.size(1)+2*pad)
    board[pad:pad+x.size(0),pad:pad+x.size(1)]=x
    if h>board.size(0) or w>board.size(1):
        raise ValueError("窗口大于填充后图像")
    rows=[]
    for i in range(0,board.size(0)-h+1,stride):
        cells=[]
        for j in range(0,board.size(1)-w+1,stride):
            cells.append((board[i:i+h,j:j+w]*k).sum())
        rows.append(torch.stack(cells))
    return torch.stack(rows)


def maxpool2_grad(x,g,stride):
    """有效 2×2 最大池化对输入的梯度。g 是上游梯度。平局取行优先首项，重叠处累加。"""
    out=torch.zeros_like(x)
    for i in range(len(g)):
        for j in range(g.size(1)):
            y,z = i*stride,j*stride
            pos=int(x[y:y+2,z:z+2].reshape(-1).argmax())
            out[y+pos//2,z+pos%2]+=g[i,j]
    return out


def residual_grad(x,w,g):
    """行样本 x[N,D]。y=x+ReLU(x@w)，w[D,D]，g=dL/dy。返回 dL/dx。"""
    return g+(g*((x@w)>0))@w.T
```

**预期输出 · 仅定义，不打印**

用全为 1 的 [2,2] 窗口扫过全为 1 的 [3,3] 图像。按默认步幅且不补零，corr2d 返回 [[4,4],[4,4]]。
<!-- /book -->

`board` 先承接填充，再从每个位置切片。`torch.stack` 把标量表达式拼起来，可以保留从输出回到输入与核的求导关系。池化里先把窗口展平，最大项下标除以 2 得行号、取余得列号。`+=` 是重叠窗口正确反传的关键。最后一段把卷积支路换成等宽全连接，专门隔离残差的导数。

`x.new_zeros` 沿用输入的设备和数值类型。把各窗口的标量结果用 `torch.stack` 叠起来，能保留到输入的求导路径，重新用数值造张量会断开。

窗口内位置 0、1、2、3 依次是左上、右上、左下、右下。用 `pos // 2` 取行、`pos % 2` 取列，再加窗口起点。

行样本先算 $`Z=XW`$，再算 $`G_Z=G\odot\mathbf1[Z\gt{}0]`$。布尔值参与乘法相当于 1 和 0。分支传回 $`G_ZW^\top`$，与直连的 G 相加才是输入梯度。

<a name="practice"></a>

## 换一个步幅独立算

把图改为无填充、步幅 2。四个输出分别为 $`-2,-4,0,2`$。接 ReLU 和一个 $`2\times2`$ 最大池化，最终应为 2。若末端上游为 1，追到原始图像上，哪个格子得到 $`+1`$，哪个得到 $`-1`$？

检查步幅为 2 的例子。右下窗口若输出 $`X_{22}-X_{33}=2`$ 并唯一胜出，给最大值传回 1，则这两个输入分别收到 1 和负 1，其余为零。

先检查 `corr2d` 能否反传，再检查 `maxpool2_grad` 是否用 `+=` 累加重叠贡献。最后让 `residual_grad` 输出和输入同形，负区间仍应有直连梯度。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 第一个核按互相关计算，左上位置是多少？**

- A. −2
- B. 2
- C. −1

<details>
<summary>核对答案与理由</summary>

**A**　核左上为 1，右下为 −1，所以计算 1−3。翻转核才会得到相反数。

</details>

**2. 某个非零位置同时是两个窗口的唯一最大值，上游分别是 1 和 2。它收到多少？**

- A. 2
- B. 1.5
- C. 3

<details>
<summary>核对答案与理由</summary>

**C**　同一输入沿两条路径影响损失，梯度要相加。

</details>

**3. 两个核宽 3 的层，第一层步幅 2，第二层步幅 1，内部点理论感受野多宽？**

- A. 5
- B. 7
- C. 9

<details>
<summary>核对答案与理由</summary>

**B**　第一层先覆盖 3 个原始位置，第二层新增两个中心间隔，每个间隔为 2。

</details>
<!-- /book -->

网页完成不翻核的滑窗。再手写 `labs/unit/cnn.py`，运行 `python -m labs.check cnn`。检查程序会用非方形核、步幅、非零填充、并列最大值与重叠窗口核对。下一节把参数共享从空间方向移到时间方向。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-cnn"></a>

#### 手写二维互相关

矩阵 x 是单通道输入，k 是核。无填充，横纵步幅均为 stride。按 PyTorch 的互相关约定返回二维输出，核的方向保持不变。

- x · 非空二维图像
- k · 高宽均不超过输入的非空核
- stride · 正整数步幅

按行排列的二维矩阵。

```python
def solve(x, k, stride):
    # 先写出每个窗口的左上角，最后一个合法起点为输入尺寸减核尺寸。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#cnn/ide/cnn)

**非对称卷积核**

输入　`[[[1,2,0],[0,3,1],[2,1,4]],[[1,0],[0,-1]],1]`

输出　`[[-2,1],[-1,-1]]`

先写出每个窗口的左上角，最后一个合法起点为输入尺寸减核尺寸。

<details>
<summary>逐步提示</summary>

1. 先写出每个窗口的左上角，最后一个合法起点为输入尺寸减核尺寸。
2. 在窗口内按同一方向逐元素相乘并求和。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**非对称卷积核**

```json
{"input":[[[1,2,0],[0,3,1],[2,1,4]],[[1,0],[0,-1]],1],"expected":[[-2,1],[-1,-1]]}
```

先写出每个窗口的左上角，最后一个合法起点为输入尺寸减核尺寸。

**尾部不够整窗**

```json
{"input":[[[1,2,3],[4,5,6]],[[1,-1]],2],"expected":[[-1]]}
```

在窗口内按同一方向逐元素相乘并求和。

**竖直卷积核**

```json
{"input":[[[1,3],[2,5]],[[2],[1]],1],"expected":[[4,11]]}
```

在窗口内按同一方向逐元素相乘并求和。

**核与输入同大**

```json
{"input":[[[1,2],[3,4]],[[1,1],[-1,-1]],3],"expected":[[-4]]}
```

只有一个窗口时步幅不再影响结果。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, k, stride):
    h, w = len(k), len(k[0])
    return [[sum(x[i+a][j+b]*k[a][b]
                 for a in range(h) for b in range(w))
             for j in range(0,len(x[0])-w+1,stride)]
            for i in range(0,len(x)-h+1,stride)]
```

</details>

**完整手写任务**　补全 [labs/unit/cnn.py](../../labs/unit/cnn.py)，从 仓库或练习包根目录运行 `python -m labs.check cnn`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [《动手学深度学习》图像卷积](https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html) 与 [池化](https://d2l.ai/chapter_convolutional-neural-networks/pooling.html) 用于滑动窗口和通道直觉。[PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) 用于核方向与尺寸约定。
- [Distill 的感受野推导](https://distill.pub/2019/computing-receptive-fields/) 展示单路径的递推和多路径网络里的对齐问题。
- [Deep Residual Learning，§3](https://arxiv.org/pdf/1512.03385) 区分恒等捷径和投影捷径，图中三层导数例子用于展示其适用边界。

<!-- book:footer -->
---

← 上一节 [2.6 完整训练循环](mlp.md)　·　[全书目录](../../README.md#contents)　·　下一节 [3.2 RNN 与时间反传](rnn.md) →
<!-- /book -->

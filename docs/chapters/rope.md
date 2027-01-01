# 4.4　从正弦位置编码到 RoPE

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 4 章　构建 Transformer](../../README.md#chapter-4)　·　[代码](#code-rope)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#rope)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#rope/ide)

建议先读　[4.1 Self-Attention](attention.md)

<details>
<summary>本节目录</summary>

- [01　只把词交给注意力会怎样](#order)
- [02　先把位置当作一个向量相加](#sinusoidal)
- [03　一次二维旋转怎样写成矩阵](#rotate)
- [04　为什么两个绝对位置会变成一个差](#relative)
- [05　用非对称向量查正负号](#numbers)
- [06　从二维到一个完整的头](#multi)
- [07　写代码时有三种顺序](#torch)
- [08　检查旋转、外推和实现边界](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

把“小猫追小狗”换成“小狗追小猫”，词没有变，施动者却换了。怎样把先后顺序送进点积？这一节先用两根可以旋转的箭头把相对位置算出来，再把二维推导扩展到每个注意力头的几十个坐标。

<a name="order"></a>

## 只把词交给注意力会怎样

先暂时去掉因果掩码和所有位置信号。若同时交换输入矩阵的两行，查询、键和值也交换两行。注意力分数按相同顺序交换行和列，加权后的输出只跟着换位置。这个结论在 [4.1 的换序推导](attention.md#practice) 中已经证明过。

在这种情况下，如果查询词本身没变，只交换两个其他词的位置，这个查询仍然面对同一批键值对。它缺少直接判断谁在左、谁在右的信息。因果掩码可以引入先后关系，但两个都在过去的词分别离当前位置几步，掩码本身没有直接给出。

我们希望有一项能体现距离和方向。固定一个词的内容，把它和另一个词同时向后挪五格，两者的相对位置没有变。如果打分里的位置因子也不变，就能把在不同起点出现的同一段间距联系起来。

<a name="sinusoidal"></a>

## 先把位置当作一个向量相加

原始 Transformer 为每个位置 $`m`$ 构造宽度 $`D`$ 的向量 $`e_m`$，与词向量 $`x_m`$ 相加。设宽度为偶数，每两个坐标组成一对。用 $`i=0,\ldots,D/2-1`$ 给这些对编号，按弧度计算。

```math
\theta_i=10000^{-2i/D},
\qquad e_{m,2i}=\sin(m\theta_i),
\qquad e_{m,2i+1}=\cos(m\theta_i).
```

当 $`D=4`$，两个角频率是 $`1`$ 和 $`0.01`$。位置 0 编码为 $`[0,1,0,1]`$。位置 1 的前两项约为 $`[0.84147,0.54030]`$，后两项约为 $`[0.01000,0.99995]`$。相同的一步位移，在两个平面上转动的角度不同。

固定频率，位置从 $`m`$ 移到 $`m+k`$。用和角公式，

```math
\begin{aligned}
\sin(a+b)&=\sin a\cos b+\cos a\sin b,\\[0pt]
\cos(a+b)&=\cos a\cos b-\sin a\sin b.
\end{aligned}
```

令 $`a=m\theta_i,b=k\theta_i`$。只要知道位移 $`k`$，就能用一个固定线性变换把这一对旧坐标变成新坐标。正弦编码因此也能为学习相对关系提供线索。

快慢频率类似不同时钟指针。位置增加一步时，按正弦、余弦顺序，新值分别为 $`s\cos\theta+c\sin\theta`$ 和 $`c\cos\theta-s\sin\theta`$，系数只取决于步长。

这里要分清“有相对关系的线索”和“最终打分只依赖位置差”。把 $`x_m+e_m`$ 和 $`x_n+e_n`$ 做投影再相乘，会出现内容对位置的交叉项。下面换一个位置进入计算的位置，直接约束查询和键的内积。

<a name="rotate"></a>

## 一次二维旋转怎样写成矩阵

本节正文仍按词元在行存储。为了推导旋转，暂时把**单个词的一对坐标**竖起来，记作列向量 $`x=[a,b]^\top`$。逆时针旋转 $`\phi`$ 后，单位向量 $`[1,0]^\top`$ 变为 $`[\cos\phi,\sin\phi]^\top`$，另一个单位向量 $`[0,1]^\top`$ 变为 $`[-\sin\phi,\cos\phi]^\top`$。

把两个结果分别放进矩阵的第一列和第二列。原向量等于 $`a`$ 倍第一根单位向量加 $`b`$ 倍第二根，旋转后也是这两项的同样组合。

```math
R(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi\\[0pt]
\sin\phi& \cos\phi
\end{bmatrix}.
```

```math
R(\phi)x=
\begin{bmatrix}
a\cos\phi-b\sin\phi\\[0pt]
a\sin\phi+b\cos\phi
\end{bmatrix}.
```

取 $`x=[3,4]^\top,\phi=\pi/2`$，得到 $`[-4,3]^\top`$，长度仍为 5。若你在代码中使用行向量，左乘结果转成行就是 $`x^\top R(\phi)^\top`$。直接把行向量右乘 $`R(\phi)`$ 会反向旋转。只查长度看不出这个错误。

把第二根单位向量 $`(0,1)^\top`$ 逆时针转 90 度，得到 $`(-1,0)^\top`$。这就确定了旋转矩阵第二列上方的负号。

<a name="relative"></a>

## 为什么两个绝对位置会变成一个差

旋转位置编码（Rotary Position Embedding，RoPE）在投影后给查询和键分别旋转。设 $`q_m,k_n`$ 是内容决定的两个二维列向量。查询位于 $`m`$，键位于 $`n`$，每前进一步逆时针转 $`\theta`$。

```math
\tilde q_m=R(m\theta)q_m,\qquad
\tilde k_n=R(n\theta)k_n.
```

对第一个结果取转置，乘法顺序要反过来。先不要跳过矩阵的中间部分。

```math
\tilde q_m^\top\tilde k_n
=q_m^\top R(m\theta)^\top R(n\theta)k_n.
```

第一步，转置把两个非对角元素对调。余弦是偶函数、正弦是奇函数，所以 $`R(a)^\top=R(-a)`$。第二步，连续旋转两个角度，角度相加。写出左上元素就能看到 $`\cos a\cos b+\sin a\sin b=\cos(b-a)`$，右上是 $`-\sin(b-a)`$。因此

记 $`a=m\theta,b=n\theta`$。$`R(a)^\top R(b)`$ 第一行是 $`(\cos a\cos b+\sin a\sin b,\sin a\cos b-\cos a\sin b)`$，即 $`(\cos(b-a),-\sin(b-a))`$。第二行同理，故只剩相对角。

```math
R(m\theta)^\top R(n\theta)
=R((n-m)\theta).
```

```math
\boxed{\tilde q_m^\top\tilde k_n
=q_m^\top R((n-m)\theta)k_n}
```

当两个位置一起平移 $`c`$，新的差为 $`(n+c)-(m+c)=n-m`$。**在未旋转的查询和键保持不变时**，点积中的位置作用只取决于这个差。把一句话放进全新的上下文，前几层的隐藏状态可能已经改变，不能保证整个网络输出逐项不变。

<a name="numbers"></a>

## 用非对称向量查正负号

让 $`q=[1,0]^\top`$，$`k=[0,1]^\top`$，$`m=2,n=1`$，为了方便手算取 $`\theta=\pi/2`$。这个角度只用于示例。

1. 查询转过 $`\pi`$，变成 $`[-1,0]^\top`$。
2. 键转过 $`\pi/2`$，也变成 $`[-1,0]^\top`$。
3. 两者点积为 1。按相对角度计算，$`n-m=-1`$，把键顺时针转 90 度得到 $`[1,0]^\top`$，和原查询点积也是 1。
4. 把差写反，键就会转成 $`[-1,0]^\top`$，点积变为 $`-1`$。若两向量相同，结果只含余弦，恰好会漏掉这种符号错误。

若 q 和 k 相同，交叉项 $`q_2k_1-q_1k_2`$ 等于零，只剩偶函数余弦。要检查相对位置的正负，换两个不同方向的向量。

图中两根箭头在起点就有 90 度的夹角。按下面的设置旋转之后，两根箭头都朝左。保持每步转角 90 度，先只把键位置从 1 改到 2。查询朝左，键朝下，两者垂直，内积就从 1 变为 0。

<!-- book:widget:rope -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/rope-1.png">
  <img src="../images/figures/rope-1.png" width="100%" alt="图 4.4-1　不同位置旋转后的查询与键">
</picture>

**图 4.4-1　不同位置旋转后的查询与键。** 查询从 (1, 0) 旋转两次，键从 (0, 1) 旋转一次，每次 90°，两者都到达 (−1, 0)。再把两个位置同时加一，旋转后的内积仍为 1。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#rope/numbers)
<!-- /book -->

现在令 $`q=[a,b]^\top,k=[c,e]^\top`$，记 $`\Delta=(n-m)\theta`$。旋转后的键为 $`[c\cos\Delta-e\sin\Delta,c\sin\Delta+e\cos\Delta]^\top`$。分别乘以 $`a,b`$，把同类项合并，得到

```math
q^\top R(\Delta)k
=(ac+be)\cos\Delta+(bc-ae)\sin\Delta.
```

代入前一组数字，余弦项系数是 0，正弦项系数是 $`-1`$。复位后同时把两个位置加一。查询位置变为 3，键位置变为 2。两根箭头都朝下，差仍为 $`-1`$，所以点积仍为 1。

<a name="multi"></a>

## 从二维到一个完整的头

每头宽度为偶数 $`d`$。把坐标 $`0,1`$ 放在第一个平面，$`2,3`$ 放在第二个平面，以此类推。第 $`i`$ 对使用 $`\theta_i=\mathrm{base}^{-2i/d}`$。每对坐标单独旋转，互不混合，在矩阵语言里就是分块对角矩阵。

宽度 4 时，左上和右下各放一个二维旋转块，另外两块全零。第 0、1 维只彼此混合，第 2、3 维也只彼此混合。

```math
\begin{bmatrix}\cos a&-\sin a&0&0\\[0pt]
\sin a&\cos a&0&0\\[0pt]
0&0&\cos b&-\sin b\\[0pt]
0&0&\sin b&\cos b\end{bmatrix},\quad a=m\theta_0,\quad b=m\theta_1.
```

| 张量 | 形状 | 含义 |
|---|---|---|
| $`Q,K`$ | $`B\times H\times T\times d`$ | 已经拆头 |
| `even` 与 `inv` | $`[d/2]`$ | 每对坐标的偶数下标和角频率 |
| `pos[:, None]` | $`T\times1`$ | 每行一个位置 |
| `angle` | $`T\times(d/2)`$ | 每个位置在每个平面上的角度 |
| `a,b` | $`B\times H\times T\times(d/2)`$ | 每对坐标的第一项与第二项 |

例如 $`d=4`$，底数 10000，位置为 2，输入向量 $`[1,0,1,0]`$。两个角度为 2 和 0.02 弧度，得到约 $`[-0.4161,0.9093,0.9998,0.0200]`$。最后一轴的四个数仍与原向量等长。

每个平面的内积贡献相加，再除以 $`\sqrt d`$，才是整个头的原始打分。RoPE 没有替你做因果掩码。前面用了一个较早的键，若把键放在未来，点积仍然可算，能否读取由 [4.3 的允许矩阵](mask.md#grid) 决定。

<a name="torch"></a>

## 写代码时有三种顺序

FP16 在 2048 附近向上的间隔是 2，2049 可能舍回 2048。先用高精度形成位置和角度，再把旋转结果转回工作精度。

<!-- book:code:rope -->
<a name="code-rope"></a>

[查看源文件 `rope.py`](../../labs/solutions/rope.py)

```python
"""4.4 相邻坐标配对的旋转位置编码。"""
import torch


def rotary(x, offset=0, base=10000.0):
    """x 为 [B,H,T,d]，offset 是起始位置。返回同形、同精度张量。"""
    t, d = x.shape[-2:]
    if d % 2 or d == 0 or offset < 0 or base <= 0:
        raise ValueError("需要偶数宽度、非负位置和正底数")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    even = torch.arange(0, d, 2, device=x.device, dtype=dtype)
    inv = base ** (-even / d)
    pos = torch.arange(offset, offset + t, device=x.device)
    angle = pos[:, None].to(dtype) * inv
    c, s = angle.cos(), angle.sin()
    a, b = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    pairs = torch.stack((a*c - b*s, a*s + b*c), dim=-1)
    return pairs.flatten(-2).to(x.dtype)
```

**预期输出 · 仅定义，不打印**

让位置 0 和位置 1 的第一对坐标都是浮点数 [1.,0.]。rotary 保留形状，位置 0 的这对数不变，位置 1 的这对数约为 [0.540,0.841]。
<!-- /book -->

第一种顺序是特征配对。`0::2` 和 `1::2` 分别取偶数、奇数下标，`stack` 将每对放回相邻位置。某些模型用前半和后半坐标配对。两种方式可以通过固定重排联系起来，直接换函数却不调整投影权重会改变已有模型的行为。

对 `[1,1,2,4]` 取 `[...,0::2]` 和 `[...,1::2]`，分别拿到 0、2 列和 1、3 列。旋转后在末尾堆叠得 `[1,1,2,2,2]`，合并末两轴恢复原形。

第二种是缓存位置。前面已有 3 个词，新块有 2 个词，`offset=3` 让它们使用 3、4 两个位置。过去的键已按自己的位置旋转过，拼接时保持原样。相同序列一次计算和分段计算应当能对齐。

第三种是精度。位置编号先用整数累加，然后转成至少单精度计算角度。若过早把相邻的较大位置转成低精度，再相乘时两个位置可能已经变成相同值。这里的实现假定同一批的起点相同。左填充或各样本缓存长度不同时应传入逐样本的位置表。

<a name="practice"></a>

## 检查旋转、外推和实现边界

角度公式可以代入很大的 $`m`$，这只说明位置因子能算出来。训练中没遇到过的相对距离、频率组合和不同的注意力分布，仍可能让长文本任务表现变差。要评估外推，固定模型和任务结构，分别改变输入长度及目标信息所在位置，观察检索正确率和困惑度。不要只测旋转有没有保长。

把 $`(1,0)`$ 与 $`(0,1)`$ 各转 90 度。结果应为 $`(0,1)`$ 与 $`(-1,0)`$。长度和内积都保持，再用两个不同角度测试相对位置。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 给固定的查询和键同时多转相同的角度，点积会怎样？**

- A. 不变
- B. 变为零
- C. 一定变大

<details>
<summary>核对答案与理由</summary>

**A**　正交变换不改变两个向量的内积，也可直接用位置差说明。

</details>

**2. 只用同向向量检查旋转方向，为什么可能漏错？**

- A. 维度不能相等
- B. 同向时正弦项的系数为零
- C. 余弦项总为零

<details>
<summary>核对答案与理由</summary>

**B**　同向时得到的是余弦的倍数。余弦对正负角度给出相同结果。

</details>

**3. 缓存已有 3 个键，添加新词时如何处理？**

- A. 所有键都从零再转一次
- B. 只给值向量做旋转
- C. 保留缓存，只用新位置旋转新查询和键

<details>
<summary>核对答案与理由</summary>

**C**　过去的键已带有先前的相位，重复旋转会破坏位置差。

</details>
<!-- /book -->

先用网页实现单对坐标的旋转。再完成 `labs/unit/rope.py`，运行 `python -m labs.check rope`。至少验证一次非对称向量的正负号、一次共同平移、一次缓存拼接。这个检查另用复数乘法计算旋转，避免复制同一个实现错误。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-rope"></a>

#### 旋转一个二维坐标对

把二维向量按指定步数逆时针旋转。角度以度数给出，允许负位置，使用 math.sin 和 math.cos 前先换到弧度。

- x　长度 2 的列表 [a,b]。
- m　有符号整数位置，绝对值至多 10000。
- degree　每步角度，介于 −360 和 360。

旋转后两个坐标的列表。

```python
import math

def solve(x, m, degree):
    # 角度等于位置乘每步转角。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#rope/ide/rope)

**直角**

输入　`[[3,4],1,90]`

输出　`[-4,3]`

第一分量使用负的正弦项。

<details>
<summary>逐步提示</summary>

1. 角度等于位置乘每步转角。
2. 乘 math.pi / 180 换为弧度，先保留两个原坐标。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**直角**

```json
{"input":[[3,4],1,90],"expected":[-4,3]}
```

第一分量使用负的正弦项。

**零位置**

```json
{"input":[[2,-3],0,33],"expected":[2,-3]}
```

角度为零时保持不动。

**反向**

```json
{"input":[[0,1],-2,45],"expected":[1,0]}
```

顺时针转 90 度。

**非直角**

```json
{"input":[[1,0],2,15],"expected":[0.8660254037844386,0.5]}
```

总角度为 30 度。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(x, m, degree):
    angle = m * degree * math.pi / 180
    c, s = math.cos(angle), math.sin(angle)
    a, b = x
    return [a*c - b*s, a*s + b*c]
```

</details>

**完整手写任务**　补全 [labs/unit/rope.py](../../labs/unit/rope.py)，从 仓库或练习包根目录运行 `python -m labs.check rope`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Attention Is All You Need，§3.5](https://arxiv.org/pdf/1706.03762#page=6) 给出加性正弦与余弦编码。这里补出固定平移与线性变换的关系。
- [RoFormer，§3.2](https://arxiv.org/pdf/2104.09864) 给出二维旋转和高维扩展。本节把列向量的旋转改写为逐坐标代码。
- [Position Interpolation](https://arxiv.org/abs/2306.15595) 讨论通过位置插值和额外训练扩展上下文。它涉及新的位置映射与验证条件，不由上面的内积恒等式自动保证。

<!-- book:footer -->
---

← 上一节 [4.3 因果与填充掩码](mask.md)　·　[全书目录](../../README.md#contents)　·　下一节 [4.5 Transformer Block](block.md) →
<!-- /book -->

# 1.6　从一个切点到随机森林与 GBDT

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 1 章　数学与机器学习](../../README.md#chapter-1)　·　[代码](#code-trees)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#trees)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#trees/ide)

建议先读　[1.5 分类评估与数据泄漏](metric.md)

<details>
<summary>本节目录</summary>

- [01　叶子给出的概率从哪来](#leaf)
- [02　怎样量化一次切分](#gini)
- [03　为什么一棵树能表达交互，却容易记住噪声](#interaction)
- [04　多棵树如何分工](#forest)
- [05　梯度提升为什么一轮接着一轮](#boost)
- [06　两种常见实现分别改了什么](#variants)
- [07　从枚举切点到拟合方向](#code)
- [08　亲手制造一次误判](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

上一节里，逻辑回归需要显式加入两个特征的乘积。树模型只拿原始特征也有一定效果。它怎样利用前一次判断，让同一个输入在不同情况下发挥不同作用？只给一列特征和五个标签，先试着把同类记录分到一起。

<a name="leaf"></a>

## 叶子给出的概率从哪来

决策树把输入空间切成几块。每个内部节点问一个问题，例如“特征 $`x`$ 是否不超过 2.5”。沿着判断一步步走到底，最后的区域叫叶节点。训练时有 $`n`$ 条记录落在这片叶子，$`k`$ 条属于正类。先规定叶子里所有记录共享一个正类概率 $`p`$。

仿照 [伯努利似然](prob.md#mle)，在叶子中最小化负对数似然，得到 $`\hat p=k/n`$。若用平方误差把二元标签当数值拟合，最优常数也等于这个比例。这个数来自有限样本。叶子里只有一个正例时，预测 1 也不意味着未来一定是正例。这解释了为什么要限制叶子的最少样本数。

<a name="gini"></a>

## 怎样量化一次切分

从同一个节点按经验比例独立、有放回地抽取两个标签。抽到不同标签的概率叫基尼不纯度。设该节点有 $`C`$ 类，各类占比 $`p_c`$。两次抽到同一类的概率为 $`\sum_c p_c^2`$，所以

```math
I=1-\sum_{c=1}^{C}p_c^2,\qquad
I_{\rm binary}=1-p^2-(1-p)^2=2p(1-p).
```

纯节点给出 0，各半时给出 $`1/2`$。现在把 $`x=1,2,3,4,5`$ 的标签依次设为 $`0,0,1,0,1`$。父节点有 $`p=2/5`$，不纯度为 0.48。切在 2.5，左叶是两个 0，右叶是 $`1,0,1`$。

```math
I_L=0,\qquad
I_R=2\cdot\frac23\cdot\frac13=\frac49.
```

一条随机记录有 $`2/5`$ 的机会去左边，有 $`3/5`$ 的机会去右边。按记录数加权，收益就是切分前减切分后。

```math
\Delta I=I-\frac{n_L}{n}I_L-\frac{n_R}{n}I_R
=0.48-\frac35\frac49\approx0.2133.
```

| 切点 | 左叶正例比例 | 右叶正例比例 | 不纯度下降 |
|---|---:|---:|---:|
| 1.5 | 0/1 | 2/4 | 0.0800 |
| 2.5 | 0/2 | 2/3 | 0.2133 |
| 3.5 | 1/3 | 1/2 | 0.0133 |
| 4.5 | 1/4 | 1/1 | 0.1800 |

所以这一层选 2.5。为什么只枚举相邻不同值的中点？在同一个空隙内挪动切点，训练样本的去向完全一样。如果两个输入相等，就不能靠这一个特征把它们分开。多维数据 $`X\in\mathbb R^{N\times D}`$ 可以逐列枚举，比较特征与切点的组合。也可以把 $`I`$ 换成 [熵](kl.md)，得到信息增益。两种指标的数值尺度不同。

看图时，上面五个 0 或 1 是标签，下面的 1 到 5 是按大小排好的特征值。虚线切在 2 和 3 之间，先只看左边，再数右边有几个正例。

<!-- book:widget:tree -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/trees-1.png">
  <img src="../images/figures/trees-1.png" width="100%" alt="图 1.6-1　在相邻样本之间选择切分点">
</picture>

**图 1.6-1　在相邻样本之间选择切分点。** 在 2.5 处切分后，左边两个标签全为 0，右边三个标签中有两个 1。按两边的样本数加权，基尼不纯度从 0.48 降到约 0.267。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#trees/gini)
<!-- /book -->

把切点移到 4.5，右边只剩一个正例。右叶虽然更纯了，左边却混入了一个正例。用两边各自的记录数加权后，收益降到 0.18。

<a name="interaction"></a>

## 为什么一棵树能表达交互，却容易记住噪声

想象第一层判断 $`v\gt{}0`$，第二层在两个分支各自判断 $`u\gt{}0`$。第一层选中不同的子树后，第二层的阈值、方向和叶子统计都可以不同。这样就能表达“同号倾向为正，异号倾向为负”。上一节的 $`uv`$ 也会随同号与异号变化。树用一块块矩形区域近似弯曲的边界。

但能表达和能学出来是两件事。完美对称的异或数据中，单看任一列切开后两边仍是正负各半，第一层收益为 0。只接受严格正收益的贪心算法会停下来，尽管深度 2 已足够。反过来，若不限制深度，即使随机标签也可能被切成纯叶子。调深度、叶子大小和剪枝强度时，要看未参与拟合的验证组。

<a name="forest"></a>

## 多棵树如何分工

随机森林（RF）让多棵树分别看不同的重采样数据，节点分裂时通常还会随机抽取一部分候选特征。每棵树给一行类别概率，最后对树求平均。这样做的动机可以直接算出来。设固定输入上单棵树的预测方差为 $`\sigma^2`$，任意两棵树预测的相关系数都是 $`\rho`$，共有 $`M`$ 棵。

```math
{\mathrm{Var}}(\bar f)
=\frac{M\sigma^2+M(M-1)\rho\sigma^2}{M^2}
=\rho\sigma^2+\frac{1-\rho}{M}\sigma^2.
```

分子有 $`M`$ 个自身方差和 $`M(M-1)`$ 个有序协方差。若 $`\rho=0.2`$、$`M=10`$，方差为原来的 $`0.28`$。若树的错误完全同步，$`\rho=1`$，再加树也没有这项好处。这个等方差等相关的模型只用来展示平均的作用。随机选特征可以降低相关性，也可能让单棵树变弱。

<a name="boost"></a>

## 梯度提升为什么一轮接着一轮

梯度提升决策树（GBDT）把多棵小树的输出逐轮加到已有分数上。先让模型 $`F_0`$ 在所有样本上输出同一个值。第 $`m`$ 轮问，若允许每个样本独立改变分数，朝哪个方向走能让损失下降？

```math
r_{im}=-\left.\frac{\partial \ell(y_i,z)}{\partial z}\right|_{z=F_{m-1}(x_i)},\qquad
F_m(x)=F_{m-1}(x)+\eta h_m(x).
```

用一棵回归树 $`h_m`$ 近似这些希望的改变量。对于半平方损失，负梯度为 $`y-z`$。对于二元交叉熵，$`z`$ 是对数几率，概率是 $`\sigma(z)`$，负梯度是 $`y-\sigma(z)`$。两种情况都常叫残差，要注意减的量不同。

在刚才五条数据上，常数最优概率为 $`2/5`$，对应 $`F_0=\log(2/3)\approx-0.4055`$。第一轮的五个目标为 $`(-0.4,-0.4,0.6,-0.4,0.6)`$。假设仍切在 2.5，用各叶平均负梯度作为更新，左边为 $`-0.4`$，右边约为 $`0.2667`$。步长 $`\eta=0.5`$ 时，

```math
p_L=\sigma(-0.4055-0.2)\approx0.3531,\qquad
p_R=\sigma(-0.4055+0.1333)\approx0.4324.
```

叶子的更新量加在分数上，所以输出仍在概率范围内。这是便于手算的一阶版本。实际库还可能重新优化各叶步长。

<a name="variants"></a>

## 两种常见实现分别改了什么

XGBoost 常用二阶近似。给一片叶子加同一个常数 $`w`$，记该叶损失一阶导数之和为 $`G`$、二阶导数之和为 $`H`$。增加 $`\lambda w^2/2`$ 的惩罚后，与 $`w`$ 有关的近似目标为

```math
J(w)\approx Gw+\tfrac12(H+\lambda)w^2,\qquad
w_*=-G/(H+\lambda).
```

求导令 $`G+(H+\lambda)w=0`$ 即可。上例左叶两条负例有 $`G=2(0.4)=0.8`$，$`H=2(0.4)(0.6)=0.48`$。若 $`\lambda=1`$，叶值约为 $`-0.541`$。它和前面直接取负梯度均值的 $`-0.4`$ 不同。分裂评价还要考虑左右叶最优目标的差和叶数代价。

CatBoost 针对类别统计里的目标泄漏以及提升中的预测偏移提出了有序处理。直觉是把训练样本排一个顺序，给当前行算某类别的目标统计时只用它前面的记录，再配合先验平滑。若用当前行自己的标签，只有一条记录的类别就可能直接泄露答案。算法内部的保护不能代替外部的按组或时间划分。

<a name="code"></a>

## 从枚举切点到拟合方向

<!-- book:code:trees -->
<a name="code-trees"></a>

[查看源文件 `trees.py`](../../labs/solutions/trees.py)

```python
"""1.6 一维二分类树桩。样本少时可枚举不同特征值之间的所有候选切点。"""
import torch


def gini(y):
    """非空的 0/1 张量，返回基尼不纯度。"""
    p=y.double().mean()
    return 2*p*(1-p)


def stump(x,y):
    """输入 [N]，按 <= 切分。返回最佳阈值、加权不纯度下降量和两叶正类比例。并列取较小阈值。"""
    values=x.unique(sorted=True).double()
    if len(values)<2:
        raise ValueError("常数特征没有切点")
    best=None
    for cut in (values[1:]+values[:-1])/2:
        left=x<=cut
        w=left.double().mean()
        gain=gini(y)-w*gini(y[left])-(1-w)*gini(y[~left])
        if best is None or gain>best[1]+1e-12:
            best=cut,gain,y[left].double().mean(),y[~left].double().mean()
    return best


def residual(z,y):
    """二元交叉熵逐样本对 logit 的负梯度，不除以批大小。"""
    return y-z.sigmoid()
```
<!-- /book -->

`unique(sorted=True)` 保证相邻候选代表不同值。`left` 形状为 $`[N]`$，是每行的去向，转成浮点再平均得到左叶比例。保留第一个最优切点可以让并列情况可复核。这里逐个切点扫描全部样本便于读懂，生产实现可以排序后维护左右累计计数，或用直方图近似候选。

<a name="practice"></a>

## 亲手制造一次误判

将图中第一条和最后一条各自复制十次，思考为什么不能直接平均两叶的不纯度。再构造一列完全相等的输入，写清“无法切分”和“某个合法切点收益刚好为零”的区别。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 阈值 4.5 时右叶只有一个正例。分裂后的加权不纯度是多少？**

- A. 0.1875
- B. 0.30
- C. 0.375

<details>
<summary>核对答案与理由</summary>

**B**　左叶正例比例为 1/4，不纯度为 0.375，乘以 4/5，右叶贡献为零。

</details>

**2. 真实标签为 1，当前概率为 0.4。二元交叉熵对分数的负梯度是多少？**

- A. 0.6
- B. −0.6
- C. 1.4

<details>
<summary>核对答案与理由</summary>

**A**　正梯度为 p−y，要拟合的是下降方向 y−p。

</details>

**3. 十棵树在固定输入上的预测完全同步，平均后的方差怎样？**

- A. 降至十分之一
- B. 降至零
- C. 保持原样

<details>
<summary>核对答案与理由</summary>

**C**　相关系数为 1 时协方差项抵消了平均的好处。

</details>
<!-- /book -->

在网页计算一个切点的收益。再手写 `labs/unit/trees.py`，用 `python -m labs.check trees` 核对最佳切点、并列和负梯度。回到 [分组项目](metric.md#data)，解释为什么这里不能把树与加入乘积的回归之间的全部差异都归给模型结构。下一章用神经元自己学习非线性特征。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-trees"></a>

#### 计算一个切点的收益

给定特征 x、二元标签 y 与切点 c，按 x≤c 和 x>c 分左右子节点，返回父节点基尼不纯度减按样本数加权的子节点不纯度。空子节点时约定返回 0。

- x · 一列特征
- y · 等长二元标签
- c · 切点

基尼不纯度的下降量。

```python
def solve(x, y, c):
    # 一个正类占比 p 的节点不纯度为 2p(1−p)。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#trees/ide/trees)

**纯叶**

输入　`[[1,2,3,4],[0,0,1,1],2]`

输出　`0.5`

每个子节点只有一种类别。

<details>
<summary>逐步提示</summary>

1. 一个正类占比 p 的节点不纯度为 2p(1−p)。
2. 子节点按样本数占比加权。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**纯叶**

```json
{"input":[[1,2,3,4],[0,0,1,1],2],"expected":0.5}
```

每个子节点只有一种类别。

**不等大小**

```json
{"input":[[1,2,3,4,5],[0,0,1,0,1],2.5],"expected":0.21333333333333332}
```

左节点 2 个，右节点 3 个。

**没有有效切分**

```json
{"input":[[3,3],[0,1],1],"expected":0}
```

按约定空节点不带来收益。

**相同特征不可拆开**

```json
{"input":[[1,1,2,2],[0,1,0,1],1],"expected":0}
```

两边的正类比例都没有改变。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, y, c):
    def imp(a):
        p = sum(a)/len(a)
        return 2*p*(1-p)
    l = [b for a,b in zip(x,y) if a<=c]
    r = [b for a,b in zip(x,y) if a>c]
    if not l or not r:
        return 0
    return imp(y)-(len(l)*imp(l)+len(r)*imp(r))/len(y)
```

</details>

**完整手写任务**　补全 [labs/unit/trees.py](../../labs/unit/trees.py)，从 仓库或练习包根目录运行 `python -m labs.check trees`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [scikit-learn 决策树](https://scikit-learn.org/stable/modules/tree.html) 介绍节点准则、加权目标和停止条件。[集成方法](https://scikit-learn.org/stable/modules/ensemble.html) 用于比较随机森林与梯度提升。
- [XGBoost 原论文，§2](https://arxiv.org/pdf/1603.02754) 给出二阶展开与正则化叶值。本节只取一片叶子复算。
- [CatBoost 原论文，§3–4](https://arxiv.org/pdf/1706.09516) 区分有序类别统计和有序提升，两者应结合不同的泄漏路径阅读。

<!-- book:footer -->
---

← 上一节 [1.5 分类评估与数据泄漏](metric.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.1 MLP 与激活函数](activations.md) →
<!-- /book -->

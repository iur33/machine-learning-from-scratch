# 1.5　分类评估、阈值与数据泄漏

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 1 章　数学与机器学习](../../README.md#chapter-1)　·　[代码](#code-metric)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#metric)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#metric/ide)

建议先读　[1.2 概率、似然与 MAP](prob.md)

<details>
<summary>本节目录</summary>

- [01　先把每一条记录分到四个格子](#matrix)
- [02　ROC 曲线与 AUC 在看哪些样本](#auc)
- [03　什么时候阈值该低于一半](#decision)
- [04　怎样给每行留一次真正没见过它的预测](#oof)
- [05　拆开一次可以复核的分组实验](#data)
- [06　从样本对到检查程序](#code)
- [07　让评估经得起反问](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

模型要在一批设备里找出需要人工复核的那几台。每天只能复核两台时，排在前面的是谁很重要。如果漏报代价很高，你可能愿意多看几台。这两个问题会用到不同的指标。先看四台设备，沿着其中一台的判断过程算一次。

<a name="matrix"></a>

## 先把每一条记录分到四个格子

把需要复核的设备记为正例，真实标签是 1。系统给每台设备打一个分数，分数达到我们定的门槛就送去复核。设备 B 确实需要复核，分数恰好是 0.40。门槛设为 0.50 时会漏掉它，降到 0.40 就能找到它。这个门槛叫**阈值**。

记真实类别为 $`y\in\{0,1\}`$，正类分数为 $`s`$，阈值为 $`t`$。本节约定 $`\hat y=\mathbf1[s\ge t]`$。分数可以是模型估计的条件概率，也可以是只用来排序的实数。越大的值越支持正类。**分数、决策、决策的代价**分开讨论。

| 设备 | 真值 | 分数 | 阈值 0.50 | 阈值 0.40 |
|---|---|---|---|---|
| A | 1 | 0.90 | 真正 TP | 真正 TP |
| B | 1 | 0.40 | 假负 FN | 真正 TP |
| C | 0 | 0.70 | 假正 FP | 假正 FP |
| D | 0 | 0.30 | 真负 TN | 真负 TN |

以正类为关注对象。“假正”指报了正却报错，“假负”指报成负而漏掉。四个计数相加必须等于样本数 $`N`$。准确率看总体，精确率关心报出来的有多少是真的，召回率关心所有真的找到了多少。后二者分别是经验条件概率 $`P(Y=1\mid\hat Y=1)`$ 与 $`P(\hat Y=1\mid Y=1)`$。

```math
\mathrm{Acc}=\frac{TP+TN}{N},\qquad
P=\frac{TP}{TP+FP},\qquad
R=\frac{TP}{TP+FN}.
```

当两者都为正时，调和平均满足 $`1/F_1=(1/P+1/R)/2`$。把上面两式换进去得到

```math
F_1=\frac{2PR}{P+R}
=\frac{2TP}{2TP+FP+FN}.
```

阈值 0.5 时四格各一个，三个常用比例和 F1 恰好都是 0.5。调到 0.4，B 被找回，精确率 $`2/3`$，召回率 1，准确率 $`3/4`$，F1 为 $`4/5`$。真实正例和预测正例都没有时分母为零，图和测试把 F1 定成 0，实际报告需要说明约定。1000 台里只有 10 台异常，全部报正常能得 99% 准确率，正类召回却为零。

<a name="auc"></a>

## ROC 曲线与 AUC 在看哪些样本

从高到低扫过所有阈值。每次跨过一个正例，纵坐标真正例率 TPR 增加 $`1/N_+`$。每跨过一个负例，横坐标假正例率 FPR 增加 $`1/N_-`$。分数相同的样本一同跨过，用直线连两端。这样得到的折线叫 ROC。

```math
\mathrm{TPR}=\frac{TP}{TP+FN},\qquad
\mathrm{FPR}=\frac{FP}{FP+TN}.
```

曲线下的面积 AUC 可以逐对算。每跨过一个负例，新增的横向宽度是 $`1/N_-`$，当时的高度是排在这个负例前的正例比例。并列的贡献折半。记正例 $`i`$ 对负例 $`j`$ 的胜分为 $`c_{ij}`$。方括号中的条件成立时指示函数取 1，否则取 0。

```math
c_{ij}=\mathbf1[s_i\gt{}s_j]+\tfrac12\mathbf1[s_i=s_j].
```

把面积加起来，正好是全部 $`N_+N_-`$ 对的平均胜分。两类都必须出现。

```math
{\mathrm{AUC}}=\frac{\sum_{i:y_i=1}\sum_{j:y_j=0}c_{ij}}{N_+N_-}.
```

A 的 0.9 同时胜过 C 和 D，B 的 0.4 只胜过 D，总共赢三对，AUC 为 $`3/4`$。移动阈值会挪动图里的圆点，整条曲线保持原样。若把所有分数平方，这些非负分数的顺序仍在，AUC 不变，但 0.7 变成 0.49，按原阈值做决定就会变。只有一个类别的验证集无法定义这个两两比较的 AUC。

看左边的四格表，行由真值决定，列由预测决定。右边的图把同一张表换成两个比例，横坐标是正常设备被误报的比例，纵坐标是异常设备被找回的比例。

<!-- book:widget:roc -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/metric-1.png">
  <img src="../images/figures/metric-1.png" width="100%" alt="图 1.5-1　分类阈值、混淆矩阵与 ROC 曲线">
</picture>

**图 1.5-1　分类阈值、混淆矩阵与 ROC 曲线。** 阈值为 0.50 时，A 被正确检出，B 漏报，C 误报，D 正确排除。左表四格各一台，右图圆点是 (0.5, 0.5)。曲线下的面积 0.75 衡量的是排序。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#metric/auc)
<!-- /book -->

保持四台设备的数据不变，把阈值从 0.50 调到 0.40。只有 B 从漏报移到正确检出。圆点从 (0.5, 0.5) 移到了 (0.5, 1)，曲线下面积仍为 0.75。代价是要复核三台设备，超过了开头的两个名额。

<a name="decision"></a>

## 什么时候阈值该低于一半

只有在分数确实能解释为条件概率的前提下，才可以直接算期望代价。设 $`p=P(Y=1\mid x)`$。判正但报错付出 $`c_{\rm FP}`$，判负却漏掉付出 $`c_{\rm FN}`$，两种正确决策代价都为 0。

```math
R(+\mid x)=(1-p)c_{\rm FP},\qquad
R(-\mid x)=p c_{\rm FN}.
```

选较小者，移项可知当 $`p\ge c_{\rm FP}/(c_{\rm FP}+c_{\rm FN})`$ 时应判正。例如误报 1、漏报 9，阈值就是 0.1。若所谓 0.9 的一批预测实际上只有一半为真，概率校准就有问题。此时即使排序很好，也不能直接相信代价计算。容量固定时还要把复核数量纳入决策。若追求 F1，应在开发数据上选阈值，最后固定它再评估。

<a name="oof"></a>

## 怎样给每行留一次真正没见过它的预测

训练集负责拟合参数，验证集帮助选特征、模型和阈值，测试集用来报告最终决定的表现。若每台设备记录四行，你希望知道的是未来新设备上的效果，就要让整台设备只出现在一边。普通随机划行可能让相邻测量分到两边。若任务是预测同一设备的未来，则还要按时间切，分组本身解决不了未来信息倒流。

K 折交叉验证把开发集分成 $`K`$ 份，轮流留一份，其他份训练。每行只收集它当验证样本那一轮的分数，拼起来叫折外预测（OOF）。分层尽量让各折的正类比例接近，分组要求同一组不能跨折。整组大小和标签构成可能不允许两者同时完美满足。

| 容易放错位置的操作 | 训练折做什么 | 验证折做什么 |
|---|---|---|
| 缺失值填补、标准化 | 估计中位数、均值和标准差 | 只应用已估计的量 |
| 无序类别 | 记录词表，学独热列或嵌入 | 保持列序并处理未见类别 |
| 按类别统计目标均值 | 训练行也用内部折外值或适当的有序统计 | 只查训练折建的表 |
| 模型融合 | 用折外分数拟合组合规则 | 用独立外层或留出集评估组合 |

给颜色随手编成 0、1、2，再交给线性分类器，会隐含同一斜率和等间距。独热编码让每类有独立的系数。整数作为嵌入表的行号时，模型读的是该行向量，编号的距离不会直接变成类别距离。需要预测后才生成的字段，例如维修结论，即使在每折内部单独预处理，也不能拿来预测是否需要维修。

<a name="data"></a>

## 拆开一次可以复核的分组实验

练习包 `projects/grouped-table` 内有 160 个虚拟组，每组 4 次观测。组内共享两个基础值，再叠加独立测量扰动，形成 $`u,v`$。构造标签的规则如下，其中 $`\varepsilon`$ 是独立高斯扰动，标准差为 0.5。生成标签后，每列各以 5% 的概率缺失。

```math
y=\mathbf1[0.6u-0.3v+1.4uv+\varepsilon\gt{}0].
```

为什么考虑乘积？固定 $`v`$ 后，$`u`$ 的有效系数为 $`0.6+1.4v`$。当 $`v`$ 从 $`1`$ 变到 $`-1`$，系数从 2 变为 $`-0.8`$。只输入 $`u,v`$ 的线性打分无法让同一斜率这样翻转。这给了我们一个事先能解释的消融实验，固定分组、填补、分类器和阈值，只加入 $`uv`$ 看效果。

| 5 折合并后的 OOF，阈值 0.5 | 准确率 | F1 | AUC |
|---|---:|---:|---:|
| 逻辑回归，两个原始特征 | 0.6625 | 0.6237 | 0.7041 |
| 逻辑回归，增加乘积 | 0.7984 | 0.7916 | 0.9027 |
| 深度上限 4 的决策树，原始特征 | 0.7844 | 0.7745 | 0.8798 |

每折 128 行，正例数依次为 70、63、64、48、56。上表来自保存的折外预测。**先合并再算**和简单平均各折的 F1 或 AUC 可能不同。尤其是合并 AUC 还要比较不同折训练出来的分数。这里只演示已知交互项的合成数据，不能从中推断真实业务最适合哪种算法。用同一份 OOF 反复挑特征和阈值，也会把验证结果挑得偏乐观。

打开图右上方的选择框，切到增加乘积的模型，对照表格。若要核对记录，在练习包根目录运行 `python projects/grouped-table/audit.py`。它用保存的预测重新计算分组、训练中位数与指标，无需训练。

<a name="code"></a>

## 从样本对到检查程序

<!-- book:code:metric -->
<a name="code-metric"></a>

[查看源文件 `metric.py`](../../labs/solutions/metric.py)

```python
"""1.5 由混淆矩阵和正负样本对检验二分类器。"""
import torch


def summary(y, scores, cutoff):
    """二元 y[N] 和浮点 scores[N]。达到阈值判正，返回 TP、FP、FN、TN、F1，零分母取 0。"""
    pred = scores>=cutoff
    truth = y.bool()
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    return tp,fp,fn,tn,2*tp/max(1,2*tp+fp+fn)


def pair_auc(y, scores):
    """小样本的 AUC，正例得分大于负例得 1，平局得半分。单一类别拒绝。"""
    pos=scores[y==1]
    neg=scores[y==0]
    if not pos.numel() or not neg.numel():
        raise ValueError("需要同时有正负样本")
    diff=pos[:,None]-neg[None,:]
    return ((diff>0).double()+.5*(diff==0).double()).mean()


def check_groups(groups, folds):
    """组号和各行被留作验证的折号。确保每个组只进入一个验证折。"""
    if len(groups)!=len(folds):
        raise ValueError("每行需要对应的折号")
    seen={}
    for g,k in zip(groups,folds):
        if seen.setdefault(int(g),int(k))!=int(k):
            raise ValueError("有组在多个验证折中出现")
    return True
```

**预期输出 · 仅定义，不打印**

标签为 [1,0,1,0]，分数为 [0.9,0.6,0.3,0.2]，阈值为 0.5。summary 统计出真阳、假阳、假阴、真阴各 1 个，F1 为 0.5。
<!-- /book -->

`pos[:,None]` 形成 $`N_+\times1`$ 的列，`neg[None,:]` 形成 $`1\times N_-`$ 的行。利用广播得到 $`N_+\times N_-`$ 个差值，这次跨行比较正是目标。大数据不要构造整个矩阵，改用排序累计。`setdefault` 第一次记录组的折号，再看到同一组时保留首个折号，用它发现跨折。

<a name="practice"></a>

## 让评估经得起反问

把 D 的分数改为 0.4，算一次平局后的 AUC。然后试想如果 B 和 C 是同一个设备，想给 F1 做自助法置信区间，应当以什么为重采样单位？组内相关时应抽设备，并携带其全部记录。固定 OOF 分数的重采样描述这批预测在组构成变化时的波动，不能覆盖重新训练的所有随机性。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 阈值从 0.50 降到 0.40，四台设备的 F1 变成多少？**

- A. 0.5
- B. 0.75
- C. 0.8

<details>
<summary>核对答案与理由</summary>

**C**　TP=2，FP=1，FN=0，F1=4/5。0.75 是准确率。

</details>

**2. 把 D 的分数改成 0.40，正例仍是 A、B。新的 AUC 是多少？**

- A. 0.625
- B. 0.75
- C. 0.5

<details>
<summary>核对答案与理由</summary>

**A**　A 赢两对，B 和 D 打平得半分，总分 2.5 除以四对。

</details>

**3. 每折都训练新模型，哪一步仍会泄漏？**

- A. 只用训练行算中位数
- B. 划分前用全表标签算类别目标均值
- C. 验证折复用训练词表

<details>
<summary>核对答案与理由</summary>

**B**　即使模型从未见到验证行，它仍能通过这张表间接读取验证标签。

</details>
<!-- /book -->

在网页写 F1，再完成 `labs/unit/metric.py`，运行 `python -m labs.check metric`。额外构造一个没有正例的批次，让 AUC 明确报告无法估计。下一节从树的角度解释为什么没提供乘积也能拟合一部分交互。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-metric"></a>

#### 阈值与 F1

输入二值标签 y、分数 scores 和阈值 t。大于等于阈值判正，返回 F1。没有真实或预测正例且分母为零时返回 0。

- y · 真实 0/1 标签
- scores · 每行对应一个分数
- t · 判正阈值

正类 F1 单个数值。

```python
def solve(y, scores, t):
    # 恰好等于阈值也判正。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#metric/ide/metric)

**边界召回**

输入　`[[1,1,0,0],[0.9,0.4,0.7,0.3],0.4]`

输出　`0.8`

恰好等于阈值也判正。

<details>
<summary>逐步提示</summary>

1. 恰好等于阈值也判正。
2. 分母可用真实正类数加预测正类数，分子是两倍真正例。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**边界召回**

```json
{"input":[[1,1,0,0],[0.9,0.4,0.7,0.3],0.4],"expected":0.8}
```

恰好等于阈值也判正。

**没有正例**

```json
{"input":[[0,0],[0.2,0.1],0.5],"expected":0}
```

分母可用真实正类数加预测正类数，分子是两倍真正例。

**误报与漏报**

```json
{"input":[[1,0,1],[0.3,0.5,0.6],0.5],"expected":0.5}
```

分母可用真实正类数加预测正类数，分子是两倍真正例。

**全漏报**

```json
{"input":[[1,1],[0,0],0.1],"expected":0}
```

没有正确预测的正例。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(y, scores, t):
    pred = [s >= t for s in scores]
    tp = sum(p*a for p,a in zip(pred,y))
    return 2*tp/max(1,sum(y)+sum(pred))
```

</details>

**完整手写任务**　补全 [labs/unit/metric.py](../../labs/unit/metric.py)，从 仓库或练习包根目录运行 `python -m labs.check metric`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [scikit-learn 分类指标](https://scikit-learn.org/stable/modules/model_evaluation.html) 用于精确率、召回率、F1 和 ROC 的定义。本节从每次横向移动的面积推导两两比较。
- [交叉验证指南](https://scikit-learn.org/stable/modules/cross_validation.html) 和 [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) 用于选择分组与分层策略。各折实际类别数来自练习包。
- [常见错误与建议](https://scikit-learn.org/stable/common_pitfalls.html) 用于检查何时拟合预处理器，特别是流水线中训练折与验证折的分工。

<!-- book:footer -->
---

← 上一节 [1.4 熵、KL 与知识蒸馏](kl.md)　·　[全书目录](../../README.md#contents)　·　下一节 [1.6 从决策树到 GBDT](trees.md) →
<!-- /book -->

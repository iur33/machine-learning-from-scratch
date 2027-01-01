# 2.6　独立写完一次 PyTorch 训练

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-mlp)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#mlp)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#mlp/ide)

建议先读　[1.5 分类评估与数据泄漏](metric.md)　·　[2.3 SGD 到 AdamW](adam.md)　·　[2.5 初始化与归一化](norm.md)

<details>
<summary>本节目录</summary>

- [01　先写出数据约定和基线](#data)
- [02　从前向到第一次更新](#step)
- [03　评估时有两个独立开关](#eval)
- [04　早停要保存哪个时刻](#stop)
- [05　独立完成一次预测](#run)
- [06　训练异常先查哪一行](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

一场训练停在第 43 轮，这一轮在训练集上的损失比第 18 轮更低。为什么最后拿去预测的，却是第 18 轮的参数？我们跟着一个小型分类器走完数据划分、参数更新和验证，再回到这两轮的真实记录。

<a name="data"></a>

## 先写出数据约定和基线

练习包里的 `projects/toy-mlp/train.py` 用两个坐标 $`a,b`$ 构造一个小分类任务。两者分别从 $`[-2,2]`$ 独立均匀抽取。同号为 1，异号为 0，然后按 0.12 的概率独立翻转标签。只给模型看 $`a,b`$，不把乘积作为特征。线性边界不能一次分开两个对角区域，隐层又不能可靠猜中独立噪声的位置。

给定坐标，原标签为 1 时，最终 $`P(Y=1\mid a,b)=0.88`$，原标签为 0 时为 0.12。若知道生成规则，只按同号判断，长期期望准确率为 88%。这不是一次有限样本测试的硬上限。独立随机噪声允许某一小批恰好全部正确。

训练、验证、测试分别取 97、181、223 条，三份数据用不同的固定种子。先用训练集每列的均值和总体标准差确定一套变换，再应用到三份数据。训练每轮打乱，批大小 16，保留最后一条。验证和测试不用打乱。

对角象限同类，一条直线分不开。二分类既可用一个 Sigmoid，也可用两类 Softmax。$`97=6\times16+1`$，最后一批只有一个样本，正好检验如何加权。

| 层与数据 | 批量形状 | 参数数 |
|---|---|---:|
| 输入、整数标签 | $`[B,2]`$、$`[B]`$ | 0 |
| `Linear(2,64)` | $`[B,64]`$ | $`2\times64+64=192`$ |
| ReLU 和 Dropout | $`[B,64]`$ | 0 |
| `Linear(64,2)` | $`[B,2]`$ | $`64\times2+2=130`$ |

总共 322 个可训练标量。这次实测把 Dropout 的丢弃率设为 0，便于观察早停本身。练习的检查程序会把它改为非零值，专门检查训练与评估模式。

<a name="step"></a>

## 从前向到第一次更新

用 `nn.Sequential` 把几层按顺序连接，框架会登记它们的参数。若改为自己继承 `nn.Module`，在构造函数里创建层，`forward` 定义输入经过它们的顺序。使用 `model(x)` 可以保留框架注册的钩子等调用逻辑。每次前向里重新创建线性层会丢掉上一次学到的参数。

把层赋给 `self` 的属性，模型才能沿子模块找到参数。普通列表里的层可改用 `ModuleList`。检查 `named_parameters()`，确认每层都在优化器能看到的集合里。

末层给出两个 logits。硬标签是整数 0 或 1，类型为 `torch.long`。取一条样本的分数为 $`(0,\log3)`$、标签为 1，Softmax 概率为 $`(1/4,3/4)`$。损失 $`-\log(3/4)\approx0.2877`$，分数梯度为 $`(1/4,-1/4)`$。如果某个隐藏分量等于 2，它对最后一层两条连线贡献的梯度就是 $`(0.5,-0.5)`$。

$`e^0/(e^0+e^{\ln3})=1/4`$。概率减去标签得 $`(1/4,3/4)-(0,1)=(1/4,-1/4)`$。每个权重的梯度就是该列误差乘相应隐藏值。

一次普通更新中，按次序完成下面四件事。

1. `optimizer.zero_grad(set_to_none=True)` 清除上次累积的参数梯度。默认反向会把新梯度加到已有梯度中。
2. `model(x)` 得到分数，`F.cross_entropy(logits, y)` 给出标量批平均损失。类别决定来自 `argmax`，它只用于统计准确率。
3. `loss.backward()` 沿本批计算图把梯度写入各参数的 `.grad`。到这里权重通常还没有动。
4. `optimizer.step()` 读取已有梯度和状态，更新参数。实测使用 AdamW，学习率 0.02、衰减系数 0.01。这个学习率针对小型示例，不能作为大模型微调建议。

`set_to_none=True` 清掉旧梯度，下一次反传才重新填入。若省略清零，新梯度会累加。`step()` 用已有梯度更新参数，不会自动清空它们。

<a name="eval"></a>

## 评估时有两个独立开关

`model.train(False)` 等价于 `model.eval()`，会切换 Dropout 和常规 BatchNorm 的行为。`torch.no_grad()` 关闭当前区域内一般运算的反向图记录，降低不必要的内存开销。前者不会自动禁止计算梯度，后者也不会自动关闭 Dropout。下面把有无优化器作为训练标志，让同一套统计代码服务两种模式。

`state_dict()` 把参数和持久缓冲区按名字列成字典。验证时用 `argmax(-1)` 为每行找分数最高的类别，和标签逐项比较后再统计。

<!-- book:code:mlp -->
<a name="code-mlp"></a>

[查看源文件 `mlp.py`](../../labs/solutions/mlp.py)

```python
"""2.6 小型多分类器。调用者把数据和模型放在同一设备。"""
import math
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def network(d, hidden, classes, p):
    """按 Linear、ReLU、Dropout、Linear 顺序搭建模型，最后输出未归一化分数。"""
    return nn.Sequential(nn.Linear(d,hidden), nn.ReLU(),
                         nn.Dropout(p), nn.Linear(hidden,classes))


def epoch(model, batches, optimizer=None):
    """batches 产出 (x,y)。提供优化器才更新。返回按样本平均损失、准确率两个数。"""
    train = optimizer is not None
    model.train(train)
    total, right, count = 0., 0, 0
    with torch.set_grad_enabled(train):
        for x,y in batches:
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits,y)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item()*len(y)
            right += int((logits.argmax(-1)==y).sum())
            count += len(y)
    if count==0:
        raise ValueError("没有可评估样本")
    return total/count, right/count


def fit(model, train_batches, valid_batches, optimizer, epochs, patience):
    """批次可重复遍历。严格改善验证损失才保存。连续 patience 轮无改善后停止。
    恢复最佳权重，切换为评估态，返回每轮的 (训练损失,验证损失) 和从 1 开始的最佳轮次。
    """
    if epochs<1 or patience<1:
        raise ValueError("轮数必须为正")
    best = float("inf")
    history = []
    for i in range(1,epochs+1):
        tr,_ = epoch(model,train_batches,optimizer)
        va,_ = epoch(model,valid_batches)
        if not math.isfinite(va):
            raise ValueError("验证损失非有限")
        history.append((tr,va))
        if va<best:
            best, best_epoch, saved = va, i, deepcopy(model.state_dict())
        elif i-best_epoch >= patience:
            break
    model.load_state_dict(saved)
    model.eval()
    return history,best_epoch
```

**预期输出 · 仅定义，不打印**

假设三轮的验证损失依次为 0.6、0.4、0.5，fit 会返回每轮的训练和验证损失，以及最佳轮次 2。模型也会恢复到第 2 轮的权重。
<!-- /book -->

`loss.item()` 拿出数值，避免把仍连接计算图的张量存一整轮。若模型在 GPU，每批都读回标量可能带来同步开销，教学实现优先让统计口径清楚。`right` 对每批算对的条数直接求和。损失采用 `loss.item()*len(y)` 还原总和。

`torch.set_grad_enabled(train)` 按布尔值决定是否记录求导路径。`model.train(train)` 另管 Dropout 等层的行为，两处开关各有作用。

设一轮有 $`M`$ 个批次，第 $`j`$ 批有 $`n_j`$ 条，框架给出的平均损失为 $`\bar L_j`$。把每个样本的损失逐项加起来，再按照它们所在的批次分组，就得到计算全体样本平均值的公式。

```math
\bar L=\frac{\sum_{j=1}^{M}\sum_{i=1}^{n_j}\ell_{ji}}{\sum_j n_j}
=\frac{\sum_j n_j\bar L_j}{\sum_j n_j}.
```

拿训练集的尾批做一次夸张的检查。六个满批的平均损失均为 0.4，最后一条损失为 3。按样本加权得 $`(96\times0.4+3)/97\approx0.427`$。若把 7 个批均值直接平均，会得到 $`(6\times0.4+3)/7\approx0.771`$。同一份预测被不同统计方式画成了两条曲线。

<a name="stop"></a>

## 早停要保存哪个时刻

训练数据反复参与更新，验证数据只帮助挑选保留哪一轮。每次得到更小的验证损失，就独立复制一份模型状态，并记录轮号。`patience=25` 表示允许连续 25 轮没有严格改善，达到该数就停止。若一直改善，就运行到预设上限。

`saved = model.state_dict()` 返回的映射中仍可能有指向参数存储的引用，继续训练会改变这些值。`deepcopy` 为这个小模型保留独立副本。大模型需要根据显存改为写文件或保存适配器。若目的是恢复训练，还要保存优化器状态、学习率调度位置、随机数状态及采样进度。这里只恢复最佳权重用于评估，加载后不使用末轮旧优化器直接续训。

只保存字典引用，后面的更新仍可能改动其中张量。用 `deepcopy` 保存当时数值，训练结束再用 `load_state_dict` 恢复。

| 轮次 | 训练损失 | 验证损失 | 当时发生了什么 |
|---|---:|---:|---|
| 1 | 0.7671 | 0.5798 | 第一次记录 |
| 18 | 0.4902 | 0.4507 | 验证损失达到本次最低 |
| 43 | 0.4594 | 0.5218 | 已连续 25 轮没有改善 |

横轴每向右一格，模型就多看了一遍训练集。沿着验证损失这条线找到最低点，再比较第 18 轮和第 43 轮的两项读数。训练损失少了约 0.031，验证损失反而多了约 0.071。

<!-- book:widget:learncurve -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/mlp-1.png">
  <img src="../images/figures/mlp-1.png" width="100%" alt="图 2.6-1　从训练曲线选出应恢复的参数">
</picture>

**图 2.6-1　从训练曲线选出应恢复的参数。** 第 18 轮的验证损失约为 0.4507。后面又训练了 25 轮，始终没有更低的验证损失。早停时应取回第 18 轮的参数。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#mlp/stop)
<!-- /book -->

恢复第 18 轮后，验证准确率为 $`147/181\approx81.22\%`$，测试准确率为 $`180/223\approx80.72\%`$，测试交叉熵约 0.4835。数据很小，只有一次固定种子运行。这个结果能说明早停的代码行为，不能说明第 18 轮对其他划分也是最佳选择。

图中训练损失来自一轮内不断更新的多个参数时刻，验证损失来自轮末的一份模型。训练损失有时高于验证损失并不矛盾。要严格比较同一模型在两组样本上的差距，应在轮末切换到评估模式，再分别评估训练集和验证集。

<a name="run"></a>

## 独立完成一次预测

先在练习包根目录完成 `labs/unit/mlp.py`。把下方内容保存到同级的 `my_run.py`，在已有 PyTorch 环境里运行 `python my_run.py`。这里的输入数据刻意取四行，目的是核对形状、调用和预测。真实训练和留出评估可以看练习包中的小项目。

`[(x,y)]` 的外层列表只含一个批次，里面有四条样本。单点写成 `[[.8,-.9]]` 时输入和两类输出都是 `[1,2]`，取最大位置后保留 `[1]`。

```python
import torch
from labs.unit.mlp import network, epoch

torch.manual_seed(43)
x = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
y = torch.tensor([1, 0, 0, 1])
model = network(2, 16, 2, 0.)
optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
for _ in range(40):
    epoch(model, [(x, y)], optimizer)
model.eval()
with torch.no_grad():
    logits = model(torch.tensor([[.8, -.9]]))
    print(logits.shape, logits.softmax(-1), logits.argmax(-1))
```

<!-- book:result -->
**预期输出 · 格式示意**

```text
torch.Size([1, 2]) tensor([[…, …]]) tensor([…])
```

先完成练习包里的 network 和 epoch。程序用 4 个样本训练 40 轮，再预测 [0.8, −0.9]。输出依次是一行两列的形状、两个类别的概率和概率较大的类别编号。下面的省略号表示随训练结果而定的数值，两项概率之和应接近 1。
<!-- /book -->

预测只对新点做前向，把分数变成概率用于展示。四行训练集的例子没有独立测试集，不能拿来报告泛化。若换回前面的标准化项目，新点也要使用同一份训练统计。

<a name="practice"></a>

## 训练异常先查哪一行

| 观察 | 优先检查 | 可执行的验证 |
|---|---|---|
| 同一输入验证两次结果不同 | 训练模式、随机增强 | 固定一个批次，确认 `model.training` 为假，逐层比较 |
| 训练损失几乎不动 | 参数没注册、梯度被切断 | 在一步更新前后比较同一个权重，检查梯度是否为 `None` |
| 训练与验证都很差 | 数据与标签错位、表达能力 | 先用极少量无噪声样本检查能否记住 |
| 训练降、验证持续升 | 过拟合或划分差异 | 恢复最佳轮，检查同组样本和特征分布 |

先对验证损失 0.8、0.6、0.6、0.7 手写早停。要求严格下降，连续两轮没改善即停。从 1 开始计数，最佳轮应为 2，停止轮应为 4。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 调用 model.eval() 后，哪件事仍可能发生？**

- A. Dropout 继续按训练概率丢弃
- B. 前向仍然建立梯度图
- C. 所有参数被自动冻结

<details>
<summary>核对答案与理由</summary>

**B**　评估模式只改变相关模块行为。禁用梯度需要另一个开关。

</details>

**2. 第 18 轮验证损失最低，之后没有严格改善，耐心值为 25。何时停、保留谁？**

- A. 43 停，留 18
- B. 42 停，留 42
- C. 43 停，留 43

<details>
<summary>核对答案与理由</summary>

**A**　从 19 到 43 共 25 次无改善，停止后恢复第 18 轮独立快照。

</details>

**3. 最后一批只有一个样本，验证集损失如何汇总？**

- A. 各批平均再平均
- B. 丢掉最后一批
- C. 按每批样本数加权再除以总样本数

<details>
<summary>核对答案与理由</summary>

**C**　每一条记录应只有一份权重。若目标按词元定义，则相应改为有效词元数。

</details>
<!-- /book -->

网页题先改正最后一批的统计。运行 `python -m labs.check mlp`，测试会制造训练与验证互相冲突的情形，确认停止轮次和恢复参数。最后不看答案，从空文件写一遍模型定义、清梯度、前向、反传、更新、评估和一次预测。通过手写再把本节标为已验收。接下来把全连接的“每个位置都能连”改成局部窗口。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-mlp"></a>

#### 验证损失的加权平均

means 是各批的平均损失，sizes 是每批的样本个数。两列等长且均非空。返回整个验证集的平均损失，让最后一个不满批次的样本也只占一份权重。

- means · 每批的平均损失
- sizes · 相应的正整数样本数

整个验证集按样本平均的损失。

```python
def solve(means, sizes):
    # 用每批均值乘该批大小还原总和。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#mlp/ide/mlp)

**最后一批只有一条**

输入　`[[1,2,6],[4,4,1]]`

输出　`2`

用每批均值乘该批大小还原总和。

<details>
<summary>逐步提示</summary>

1. 用每批均值乘该批大小还原总和。
2. 除以真实样本数总和。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**最后一批只有一条**

```json
{"input":[[1,2,6],[4,4,1]],"expected":2}
```

用每批均值乘该批大小还原总和。

**大小相差两倍**

```json
{"input":[[2,5],[1,2]],"expected":4}
```

除以真实样本数总和。

**单个批次**

```json
{"input":[[0.25],[7]],"expected":0.25}
```

除以真实样本数总和。

**等大批次**

```json
{"input":[[0,2,1],[4,4,4]],"expected":1}
```

等大时应该退化成普通均值。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(means, sizes):
    return sum(m*s for m,s in zip(means,sizes))/sum(sizes)
```

</details>

**完整手写任务**　补全 [labs/unit/mlp.py](../../labs/unit/mlp.py)，从 仓库或练习包根目录运行 `python -m labs.check mlp`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [PyTorch 训练循环教程](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) 用于前向、更新与验证的分工。这里补了不等长尾批与早停回滚。
- [保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) 解释为何保存最佳权重时要独立复制，以及继续训练还需要哪些状态。
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html) 用于界定固定种子的作用。曲线和数值来自练习包 `projects/toy-mlp/report.json`，采用单线程 CPU 和 PyTorch 2.5.1。

<!-- book:footer -->
---

← 上一节 [2.5 初始化与归一化](norm.md)　·　[全书目录](../../README.md#contents)　·　下一节 [3.1 卷积、池化与残差](cnn.md) →
<!-- /book -->

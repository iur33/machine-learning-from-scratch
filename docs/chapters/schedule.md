# 2.4　学习率调度、梯度裁剪与正则化

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 2 章　神经网络与训练](../../README.md#chapter-2)　·　[代码](#code-schedule)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#schedule)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#schedule/ide)

建议先读　[2.3 SGD 到 AdamW](adam.md)

<details>
<summary>本节目录</summary>

- [01　先确定你在数什么](#clock)
- [02　从直线预热到半个余弦](#curve)
- [03　大梯度应该从哪里截住](#clip)
- [04　为什么训练时要把留下来的数放大](#dropout)
- [05　训练程序里怎样排顺序](#code)
- [06　让曲线和数字相互核对](#practice)
- [07　参考与阅读建议](#sources)

</details>
<!-- /book -->

两次训练用了相同的 AdamW 和相同的峰值学习率。第一份代码每读一小批数据就调一次学习率，第二份代码累积四小批才调一次。它们在第一次真正更新参数时，可能已经差了好几步。要弄清第一次更新用的学习率，先分别数一数读了几批数据、改了几次参数。

<a name="clock"></a>

## 先确定你在数什么

把数据集完整走一遍叫一个 epoch。每从数据加载器取出一批，做一次前向和反向，可以称为一次迭代。若显存装不下想要的批量，就把一批拆成多个微批次，先把梯度相加，到边界才执行一次优化器更新。**批次计数与参数更新计数现在不同。**

例如 97 条训练数据，批大小 16，保留尾批。一轮读 7 批，最后一批只有一条。若每 4 批更新且轮末把剩余梯度用完，一轮共 2 次更新。对按更新步数定义的日程，应推进 2 次。若混合精度溢出导致一次更新被跳过，还要决定日程是按计划尝试还是按实际完成推进，并在实验配置里写明。

若第一批 4 条、第二批 1 条，两批平均损失为 1 和 6，整个窗口的平均是 $`(4\times1+1\times6)/5=2`$。把两个批平均再平均会得到 3.5。对语言模型还要数有效预测词元。设第 $`j`$ 个微批有 $`n_j`$ 个有效目标，平均损失为 $`L_j`$，总梯度应为

```math
\nabla L=\sum_j\frac{n_j}{\sum_k n_k}\nabla L_j.
```

累积时按这个权重反向，或让每批上交损失之和再除以窗口总数。对依赖整批统计的 BatchNorm，微批和真正的大批量前向并不相同，光调整损失分母也无法消除差异。

把多批梯度攒起来可只更新一次。半精度溢出时可能整次跳过，各参数组也可有自己的学习率。因此先分清读了几批和实际更新了几次。

<a name="curve"></a>

## 从直线预热到半个余弦

初始阶段模型分数、激活和优化器的历史统计都在快速变化。预热（warmup）用若干次较小更新逐步升到峰值，以降低过早走大步的风险。之后可以逐渐减小步长，减少在低损失区域的来回移动。它是一种可检验的训练选择，很多小任务并不需要长预热。

设 $`t`$ 为日程的位置，$`S`$ 为终点，$`W`$ 为预热步数，$`\eta_{\max}`$ 是峰值。先从 0 到 $`W`$ 做线性插值。若 $`W=0`$，跳过这段。

```math
\eta(t)=\eta_{\max}\frac{t}{W},\quad 0\le t\le W.
```

后半段把位置映射到 $`[0,1]`$，取余弦从 1 走到 $`-1`$。先加 1 再除以 2，便得到从 1 到 0 的权重。用它缩放峰值与最低值的差。

```math
u=\frac{t-W}{S-W},\qquad
\eta(t)=\eta_{\min}+
\frac{\eta_{\max}-\eta_{\min}}{2}(1+\cos(\pi u)).
```

沿用每轮更新 2 次的例子，训练 4 轮，一共更新 8 次。约定预热花 2 次更新，用峰值的倍数表示学习率。于是 $`S=8`$、$`W=2`$、峰值为 1、下限为 0.2。位置 1、2 的相对值为 0.5 和 1。位置 4 时 $`u=1/3`$，余弦为 $`1/2`$，结果 0.8。位置 8 只剩 0.2。图里还画了起点 0，这样可以检查边界。若总共计划 8 次更新，并决定首步就用非零学习率，就在每次更新前传入 $`t=1,\dots,8`$。

`lr_at` 接受从 0 到 S 的位置。无预热且要从峰值开始时可取 0 到 S−1，最后一步还没到下限。有预热时取 1 到 S 可避开起点零值。`param_groups` 是一组字典，逐组设置 `lr`。

先固定预热步数为 2，只移动“调度位置”。第一轮结束时已经读了 7 批，横轴却刚到 2。沿竖线向上找，恰好碰到曲线最高点。

<!-- book:widget:schedule -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/schedule-1.png">
  <img src="../images/figures/schedule-1.png" width="100%" alt="图 2.4-1　先预热再按余弦衰减的学习率">
</picture>

**图 2.4-1　先预热再按余弦衰减的学习率。** 横轴是调度位置。第 2 步结束预热，学习率到达峰值。到第 8 步仍保留峰值的 20%，因此最后的更新量不一定为零。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#schedule/curve)
<!-- /book -->

若误把第 7 批当作第 7 次更新，$`u=5/6`$，读到的只有峰值的约 25.4%。同样的日程，计数单位一错，第一轮就从刚结束预热变成快衰减完了。

采用框架提供的调度器时，还要看它是否在创建时已经设置过初始学习率。最稳妥的自检是在执行 `optimizer.step()` 前记录参数组的实际学习率，对照首步、转折和末步。切勿既手调参数组又额外让另一个调度器改同一组值。

<a name="clip"></a>

## 大梯度应该从哪里截住

很深的计算图需要连乘许多局部导数。如果同一方向不断被放大，梯度范数可能突然变得极大，这叫梯度爆炸。单个异常样本或数值溢出也会表现为梯度异常。先分清“很大但有限”和“已经是无穷或无效值”。

把所有待更新参数的梯度展平，想成一条长向量 $`g`$。记各块为 $`G_j`$。全局二范数裁剪只改变向量长度，保留方向。

```math
r=\sqrt{\sum_j\sum_i G_{j,i}^2},\qquad
\tilde g=\begin{cases}g&r\le c\\(c/r)g&r\gt{}c.\end{cases}
```

两块梯度分别为 $`[3,0]`$ 与 $`[-4]`$，合起来长度 5。阈值 $`c=2`$，两块统一乘 0.4，得到 $`[1.2,0]`$ 和 $`[-1.6]`$。若逐项截到 $`[-2,2]`$，得到 $`[2,0,-2]`$，方向变了，总长度也高于 2。每块单独裁剪也有类似风险。

用 SGD 时，单纯任务梯度导致的步长可限到 $`\eta c`$。Adam 还会用历史动量和逐坐标归一化，衰减另行作用，所以相同上界不能生搬硬套。记录裁剪前范数和触发频率，长期每步触发时，检查损失归约、学习率和数据分布，别只把阈值加大。

普通梯度下降有 $`\|\Delta w\|_2=\eta\|g\|_2`$，所以裁剪梯度也限制了位移。自适应优化器还会缩放各坐标。若范数已是 `inf` 或 `NaN`，先排查非有限值。

<a name="dropout"></a>

## 为什么训练时要把留下来的数放大

Dropout 随机把一部分单元输出置零，让后面的层不能总依赖某几个固定特征。记丢弃概率为 $`p\lt{}1`$，保留指示量 $`M`$ 服从成功率 $`1-p`$ 的伯努利分布。固定输入标量 $`a`$，训练时按以下方式缩放。

```math
\tilde a=\frac{Ma}{1-p},\qquad
\mathbb E[\tilde a\mid a]=a,\qquad
{\mathrm{Var}}(\tilde a\mid a)=\frac{p}{1-p}a^2.
```

方差的来源是 $`M^2=M`$，所以二阶矩为 $`a^2/(1-p)`$，再减去均值平方 $`a^2`$。若 $`a=4,p=0.5`$，一半机会得到 0，另一半得到 8。平均仍是 4。反传时使用前向那张掩码，导数也乘 $`M/(1-p)`$。评估时直接使用原值。前后有非线性时，保持这个单元的期望不等于保证最终预测的期望完全相同。

输入 4，丢弃率一半，训练时等概率输出 0 或 8。均值 4，平方均值 32，方差 $`32-4^2=16`$。推理时直接输出 4，方差为零。

样本量小的时候 Dropout 也可能改善泛化，或者因为噪声太大加剧欠拟合。“只在大样本下有效”缺少充分条件。把同一数据切分、相同更新预算、多个种子下的验证曲线放在一起，才能评估这一次设置是否有帮助。

<a name="code"></a>

## 训练程序里怎样排顺序

<!-- book:code:schedule -->
<a name="code-schedule"></a>

[查看源文件 `schedule.py`](../../labs/solutions/schedule.py)

```python
"""2.4 调度计数以参数更新次数为准。"""
import math
import torch


def lr_at(step, total, warmup, peak, floor):
    """在 0..total 上线性升到 peak 后按半个余弦降到 floor。warmup=0 时从 peak 开始。"""
    if not (0<=step<=total and 0<=warmup<total and 0<=floor<=peak):
        raise ValueError("检查步数和学习率边界")
    if warmup and step<=warmup:
        return peak*step/warmup
    p = (step-warmup)/(total-warmup)
    return floor + .5*(peak-floor)*(1+math.cos(math.pi*p))


def clip(grads, limit):
    """同设备的稠密梯度列表。返回裁剪前总二范数和新列表。精确投影，不额外加 epsilon。"""
    if limit<=0 or not grads:
        raise ValueError("需要非空列表和正阈值")
    norm = sum(g.square().sum() for g in grads).sqrt()
    if not torch.isfinite(norm):
        raise ValueError("先排查非有限梯度")
    scale = limit / norm.clamp_min(limit)
    return norm,[g*scale for g in grads]


def dropout(x, keep_mask, p, training):
    """p 为丢弃率，范围 [0,1)。给定同形布尔保留图。实现训练期反向缩放与推理期恒等。"""
    if not 0<=p<1:
        raise ValueError("要求 0 <= p < 1")
    return x * keep_mask / (1-p) if training else x
```

**预期输出 · 仅定义，不打印**

只有一组梯度 [3,4]，裁剪上限为 1。clip 返回原长度 5 和只含 [0.6,0.8] 的梯度列表，方向保持不变。
<!-- /book -->

`norm.clamp_min(limit)` 让范数很小时缩放因子恰为 1，全零也不用除零。函数实现的是理想公式，框架版为了稳定可能在分母加小常数。采用普通精度、批内样本等权时，一次更新可以写成下面这样。`window` 为已经收集好的非空微批列表，`step` 从 1 开始。

一次更新开始时清空旧梯度。每批立即反传，梯度累加，计算图可以释放。最后按实际样本数归一，裁剪后只更新一次。尾批不足时尤其要核对分母。

```python
def update(model, optimizer, window, step, total, warmup, peak, floor):
    optimizer.zero_grad(set_to_none=True)
    n = sum(len(y) for x, y in window)
    for x, y in window:
        loss = torch.nn.functional.cross_entropy(model(x), y, reduction="sum")
        (loss / n).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1., error_if_nonfinite=True)
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step, total, warmup, peak, floor)
    optimizer.step()
    return norm.item()
```

<!-- book:result -->
**预期输出**

这里只定义 update，不会打印。调用时要有模型、优化器、微批数据和前面的 lr_at。若累积后的两块梯度为 [3, 0] 和 [−4]，函数返回裁剪前的总长度 5.0。代码把长度限制在 1 以内，再更新一次参数。
<!-- /book -->

这里只使用一个公用学习率。若不同参数组另有比例，调度时应保留比例。启用损失缩放时，需要先还原，再裁剪已累积的梯度，见 [混合精度](amp.md)。正则化还有其他途径，例如惩罚参数大小、验证集早停、在标签保持不变的前提下做数据增强。把 6 旋转成 9 却保留原标签，可能引入错误监督。增强需要有任务依据。

<a name="practice"></a>

## 让曲线和数字相互核对

把 8 步日程的预热改为 4 步。先估算第 2、4、6 步，再用图核对。随后在纸上分别对 $`[3,0]`$ 和 $`[-4]`$ 裁剪，再把两块拼起来看总长度。哪一种做法保证了之前定义的全局约束？

`lr_at(step,total,warmup,peak,floor)` 返回学习率，要求步数在 0 到 total 之间，预热步数非负且小于 total，最低学习率在零和峰值之间。`clip(grads,limit)` 返回裁剪前标量范数和新列表。空列表、非正限值或非有限范数都会报错。`dropout(x,keep_mask,p,training)` 返回同形张量，保留图必须同形且为布尔型，丢弃率满足 $`0\le p\lt{}1`$。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 两批分别有 4 条和 1 条，平均损失为 1 和 6。全体样本平均是多少？**

- A. 2
- B. 3.5
- C. 7

<details>
<summary>核对答案与理由</summary>

**A**　先按批还原总损失为 4 和 6，再除以 5。

</details>

**2. 两块梯度长度分别是 3 和 4，全局裁到 2。两块各自缩放多少？**

- A. 2/3 与 1/2
- B. 都乘 0.4
- C. 都乘 0.5

<details>
<summary>核对答案与理由</summary>

**B**　总长度是 5，要保留方向就共用 2/5 这个系数。

</details>

**3. 丢弃概率 0.2，输入 4，训练时保留下来应输出多少？**

- A. 4
- B. 3.2
- C. 5

<details>
<summary>核对答案与理由</summary>

**C**　保留概率是 0.8，训练期除以 0.8，推理期原样通过。

</details>
<!-- /book -->

网页题专门检验跨参数共用缩放系数。完成 `labs/unit/schedule.py` 后运行 `python -m labs.check schedule`。你需要同时通过全零、非有限梯度、首末调度点和训练评估切换。下一节继续追问，网络刚初始化时，能否先让不同层的数值尺度相对稳定？

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-schedule"></a>

#### 全局梯度裁剪

把两个参数的梯度拼起来看成一个向量。若它的二范数超过正阈值 c，按同一个系数缩短两个梯度，保持方向。

- a · 第一组梯度
- b · 第二组梯度，长度可不同
- c · 正的范数上限

按原顺序返回两个列表 [裁剪后的 a, 裁剪后的 b]。

```python
import math

def solve(a, b, c):
    # 所有坐标的平方和只开一次根号。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#schedule/ide/schedule)

**3、4、5 三角形**

输入　`[[3,0],[-4],2]`

输出　`[[1.2,0],[-1.6]]`

两组统一缩放 0.4。

<details>
<summary>逐步提示</summary>

1. 所有坐标的平方和只开一次根号。
2. 整体范数未超限时，包括全零情形，直接保留原值。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**3、4、5 三角形**

```json
{"input":[[3,0],[-4],2],"expected":[[1.2,0],[-1.6]]}
```

两组统一缩放 0.4。

**全零**

```json
{"input":[[0],[0,0],1],"expected":[[0],[0,0]]}
```

先比较大小，避免除零。

**无需缩放**

```json
{"input":[[1,-2],[2],4],"expected":[[1,-2],[2]]}
```

不要把小梯度放大。

**两组都未单独超限**

```json
{"input":[[3],[4],4],"expected":[[2.4],[3.2]]}
```

每个分量都没有超限也可能发生全局裁剪。

</details>

<details>
<summary>核对参考实现</summary>

```python
import math

def solve(a, b, c):
    n = math.sqrt(sum(v*v for v in a+b))
    s = c/n if n > c else 1
    return [[s*x for x in a],[s*x for x in b]]
```

</details>

**完整手写任务**　补全 [labs/unit/schedule.py](../../labs/unit/schedule.py)，从 仓库或练习包根目录运行 `python -m labs.check schedule`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [大批量训练中的逐渐预热](https://arxiv.org/pdf/1706.02677) 与 [SGDR](https://arxiv.org/pdf/1608.03983) 分别提供预热动机和周期内的余弦形式。本节只用一次衰减，不执行重启。
- [Pascanu 等关于循环网络训练困难的论文](https://proceedings.mlr.press/v28/pascanu13.html) 给出梯度爆炸与范数裁剪的关系。[PyTorch 梯度裁剪](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) 用于核对全局范数及原位修改。
- [Dropout 论文](https://jmlr.org/papers/v15/srivastava14a.html) 讨论随机子网络。本节把缩放放在训练期，便于与 PyTorch 代码对照。

<!-- book:footer -->
---

← 上一节 [2.3 SGD 到 AdamW](adam.md)　·　[全书目录](../../README.md#contents)　·　下一节 [2.5 初始化与归一化](norm.md) →
<!-- /book -->

# 学习率调度、梯度裁剪与正则化

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#schedule) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#schedule/ide) · [手写接口](../../labs/unit/schedule.py) · [参考实现](../../labs/solutions/schedule.py) <!-- handbook-navigation -->

两次训练用了相同的 AdamW 和相同的峰值学习率。第一份代码每读一小批数据就调一次学习率，第二份代码累积四小批才调一次。它们在第一次真正更新参数时，可能已经差了好几步。先在图里找出峰值对应的更新位置。

<!-- widget:schedule -->

## 先确定你在数什么 {#clock}

把数据集完整走一遍叫一个 epoch。每从数据加载器取出一批，做一次前向和反向，可以称为一次迭代。若显存装不下想要的批量，就把一批拆成多个微批次，先把梯度相加，到边界才执行一次优化器更新。**批次计数与参数更新计数现在不同。**

例如 97 条训练数据，批大小 16，保留尾批。一轮读 7 批，最后一批只有一条。若每 4 批更新且轮末把剩余梯度用完，一轮共 2 次更新。对按更新步数定义的日程，应推进 2 次。若混合精度溢出导致一次更新被跳过，还要决定日程是按计划尝试还是按实际完成推进，并在实验配置里写明。

若第一批 4 条、第二批 1 条，两批平均损失为 1 和 6，整个窗口的平均是 $(4\times1+1\times6)/5=2$。把两个批平均再平均会得到 3.5。对语言模型还要数有效预测词元。设第 $j$ 个微批有 $n_j$ 个有效目标，平均损失为 $L_j$，总梯度应为

$$
\nabla L=\sum_j\frac{n_j}{\sum_k n_k}\nabla L_j.
$$

累积时按这个权重反向，或让每批上交损失之和再除以窗口总数。对依赖整批统计的 BatchNorm，微批和真正的大批量前向并不相同，光调整损失分母也无法消除差异。

## 从直线预热到半个余弦 {#curve}

初始阶段模型分数、激活和优化器的历史统计都在快速变化。预热（warmup）用若干次较小更新逐步升到峰值，以降低过早走大步的风险。之后可以逐渐减小步长，减少在低损失区域的来回移动。它是一种可检验的训练选择，很多小任务并不需要长预热。

设 $t$ 为日程的位置，$S$ 为终点，$W$ 为预热步数，$\eta_{\max}$ 是峰值。先从 0 到 $W$ 做线性插值。若 $W=0$，跳过这段。

$$
\eta(t)=\eta_{\max}\frac{t}{W},\quad 0\le t\le W.
$$

后半段把位置映射到 $[0,1]$，取余弦从 1 走到 $-1$。先加 1 再除以 2，便得到从 1 到 0 的权重。用它缩放峰值与最低值的差。

$$
u=\frac{t-W}{S-W},\qquad
\eta(t)=\eta_{\min}+
\frac{\eta_{\max}-\eta_{\min}}{2}(1+\cos(\pi u)).
$$

图中 $S=8$、$W=2$、峰值为 1、下限为 0.2。位置 1、2 的相对值为 0.5 和 1。位置 4 时 $u=1/3$，余弦为 $1/2$，结果 0.8。位置 8 只剩 0.2。图里还画了起点 0，这样可以检查边界。若总共计划 8 次更新，并决定首步就用非零学习率，就在每次更新前传入 $t=1,\dots,8$。

采用框架提供的调度器时，还要看它是否在创建时已经设置过初始学习率。最稳妥的自检是在执行 `optimizer.step()` 前记录参数组的实际学习率，对照首步、转折和末步。切勿既手调参数组又额外让另一个调度器改同一组值。

## 大梯度应该从哪里截住 {#clip}

很深的计算图需要连乘许多局部导数。如果同一方向不断被放大，梯度范数可能突然变得极大，这叫梯度爆炸。单个异常样本或数值溢出也会表现为梯度异常。先分清“很大但有限”和“已经是无穷或无效值”。

把所有待更新参数的梯度展平，想成一条长向量 $g$。记各块为 $G_j$。全局二范数裁剪只改变向量长度，保留方向。

$$
r=\sqrt{\sum_j\sum_i G_{j,i}^2},\qquad
\tilde g=\begin{cases}g&r\le c\\(c/r)g&r>c.\end{cases}
$$

两块梯度分别为 $[3,0]$ 与 $[-4]$，合起来长度 5。阈值 $c=2$，两块统一乘 0.4，得到 $[1.2,0]$ 和 $[-1.6]$。若逐项截到 $[-2,2]$，得到 $[2,0,-2]$，方向变了，总长度也高于 2。每块单独裁剪也有类似风险。

用 SGD 时，单纯任务梯度导致的步长可限到 $\eta c$。Adam 还会用历史动量和逐坐标归一化，衰减另行作用，所以相同上界不能生搬硬套。记录裁剪前范数和触发频率，长期每步触发时，检查损失归约、学习率和数据分布，别只把阈值加大。

## 为什么训练时要把留下来的数放大 {#dropout}

Dropout 随机把一部分单元输出置零，让后面的层不能总依赖某几个固定特征。记丢弃概率为 $p<1$，保留指示量 $M$ 服从成功率 $1-p$ 的伯努利分布。固定输入标量 $a$，训练时按以下方式缩放。

$$
\tilde a=\frac{Ma}{1-p},\qquad
\mathbb E[\tilde a\mid a]=a,\qquad
\operatorname{Var}(\tilde a\mid a)=\frac{p}{1-p}a^2.
$$

方差的来源是 $M^2=M$，所以二阶矩为 $a^2/(1-p)$，再减去均值平方 $a^2$。若 $a=4,p=0.5$，一半机会得到 0，另一半得到 8。平均仍是 4。反传时使用前向那张掩码，导数也乘 $M/(1-p)$。评估时直接使用原值。前后有非线性时，保持这个单元的期望不等于保证最终预测的期望完全相同。

样本量小的时候 Dropout 也可能改善泛化，或者因为噪声太大加剧欠拟合。“只在大样本下有效”缺少充分条件。把同一数据切分、相同更新预算、多个种子下的验证曲线放在一起，才能评估这一次设置是否有帮助。

## 训练程序里怎样排顺序 {#code}

<!-- code:schedule -->

`norm.clamp_min(limit)` 让范数很小时缩放因子恰为 1，全零也不用除零。函数实现的是理想公式，框架版为了稳定可能在分母加小常数。采用普通精度、批内样本等权时，一次更新可以写成下面这样。`window` 为已经收集好的非空微批列表，`step` 从 1 开始。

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

这里只使用一个公用学习率。若不同参数组另有比例，调度时应保留比例。启用损失缩放时，需要先还原，再裁剪已累积的梯度，见 [混合精度](https://iur33.github.io/dl-posttraining-handbook/#amp)。正则化还有其他途径，例如惩罚参数大小、验证集早停、在标签保持不变的前提下做数据增强。把 6 旋转成 9 却保留原标签，可能引入错误监督。增强需要有任务依据。

## 让曲线和数字相互核对 {#practice}

把 8 步日程的预热改为 4 步。先估算第 2、4、6 步，再用图核对。随后在纸上分别对 $[3,0]$ 和 $[-4]$ 裁剪，再把两块拼起来看总长度。哪一种做法保证了之前定义的全局约束？

<!-- widget:questions -->

网页题专门检验跨参数共用缩放系数。完成 `labs/unit/schedule.py` 后运行 `python -m labs.check schedule`。你需要同时通过全零、非有限梯度、首末调度点和训练评估切换。下一节继续追问，网络刚初始化时，能否先让不同层的数值尺度相对稳定？

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [大批量训练中的逐渐预热](https://arxiv.org/pdf/1706.02677) 与 [SGDR](https://arxiv.org/pdf/1608.03983) 分别提供预热动机和周期内的余弦形式。本节只用一次衰减，不执行重启。
- [Pascanu 等关于循环网络训练困难的论文](https://proceedings.mlr.press/v28/pascanu13.html) 给出梯度爆炸与范数裁剪的关系。[PyTorch 梯度裁剪](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) 用于核对全局范数及原位修改。
- [Dropout 论文](https://jmlr.org/papers/v15/srivastava14a.html) 讨论随机子网络。本节把缩放放在训练期，便于与 PyTorch 代码对照。

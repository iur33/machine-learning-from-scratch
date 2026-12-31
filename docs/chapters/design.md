# 9.1　算术推理项目：从训练串到独立测试

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 9 章　项目、诊断与面试](../../README.md#chapter-9)　·　[代码](#code-design)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#design)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#design/ide)

建议先读　[5.5 从头训练 MiniGPT](minigpt.md)　·　[6.1 SFT 与多轮标签](sft.md)　·　[8.6 数据与评测](evaluation.md)

<details>
<summary>本节目录</summary>

- [01　先规定模型要交出什么](#protocol)
- [02　同一来源的题必须去同一个集合](#data)
- [03　1064 万个参数从哪里来](#network)
- [04　训练分支与可比范围](#branches)
- [05　怎样读项目记录](#files)
- [06　放大到 5 亿参数，需要多少显存](#capacity)
- [07　复现实验前先区分三个层次](#practice)
- [08　参考与阅读建议](#sources)

</details>
<!-- /book -->

算式 $`28+37`$ 的答案是 65。模型也写了 065，却把个位向十位的进位写成了 0。这条回答该得几分？我们先确定判分规则，再用它读懂后面的训练记录。

<a name="protocol"></a>

## 先规定模型要交出什么

项目叫 `tiny-reasoner`。所有题目是 $`00`$ 到 $`99`$ 的两个整数相加，输出总和永远写成三位，包括前导零。只要求两个可以由算术检验的中间量。它们是输出的一部分，不能据此声称我们观察到了模型内部真正的推理过程。

| 阶段 | 可见前缀 | 要预测的部分 |
|---|---|---|
| 预训练例串 | `^` | 依次预测 `28+37=065$` |
| 指令微调 | `^?28+37:` | `5/1=065$` |
| 生成评估 | `^?28+37:` | 最多 8 个字符，首个 `$` 结束 |

每个字符就是一个词元。词表为 `_^$0123456789+?/:=`，共 18 项。下划线、尖帽和美元符号分别约定为占位、起始和结束。网页评分器直接读已经解码好的回答，不会擅自补空格或修格式。上面这道题只是协议示范，题目划分由固定种子决定。

给定操作数 $`a,b`$，先取末位相加。整数除法和取余能把和分成进位与当前位。

```math
s=(a\bmod 10)+(b\bmod 10),\qquad
u=s\bmod 10,\qquad c=\lfloor s/10\rfloor
```

对 $`28+37`$ 有 $`8+7=15`$，所以 $`u=5,c=1`$。输入 `5/0=065$` 时格式和结果都对，步骤错。设 $`F,T,A`$ 分别表示格式、两个中间量、最后总和是否合格。格式失败时后两项也记 0。

```math
R=0.1F+0.2T+0.7A,\qquad
E=FTA
```

先只看回答 `5/0=065$`。“5”是个位，“0”是声称的进位，“065”是总和。斜杠后的 0 才是这次出错的位置。格式给 0.1 分，步骤不给分，结果给 0.7 分。把斜杠后的 0 改成 1，看看两个指标各增加了多少。

<!-- book:widget:workflow -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/design-1.png">
  <img src="../images/figures/design-1.png" width="100%" alt="图 9.1-1　算术题的部分奖励与严格判分">
</picture>

**图 9.1-1　算术题的部分奖励与严格判分。** 28 加 37 的个位是 5，还要向十位进 1。图中回答写对了总和 065，却把进位写成 0。按分项规则能拿 0.8 分，严格全对仍记 0。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#design/protocol)
<!-- /book -->

原回答的奖励 $`R=0.8`$，严格全对 $`E=0`$。修正进位后，奖励增加 0.2，严格全对从 0 变成 1。输入 `5/1=075$` 则是 $`R=0.3,E=0`$。完全正确得 1。任何格式错误都得 0。训练使用连续程度更细的部分分，报告以严格全对率为主。这两个数要分开保留。

<a name="data"></a>

## 同一来源的题必须去同一个集合

把两个操作数排序作为组键。先遍历所有 $`0\le a\le b\le99`$，对每组随机决定一次书写顺序，再整体洗牌切分。这样 $`28+37`$ 和 $`37+28`$ 不会跨集合出现。组数为 $`100\times101/2=5050`$。项目没有下载外部语料或使用个人项目数据。

| 集合 | 题数 | 用途 |
|---|---:|---|
| 预训练 | 2700 | 普通等式，全序列下一词损失 |
| SFT | 800 | 同一批指令示范用于全参与低秩分支 |
| 对齐 | 700 | 构建 DPO 偏好对，也提供 GRPO 提示 |
| 验证 | 250 | 训练曲线、诊断和缓存检查 |
| 测试 | 600 | 主实验每个预先指定分支只取末步结果 |

固定数据种子 314159。训练种子为 314159、271828、161803，改变初始化与采样，题目划分不动。三个种子面对的是**同一套 600 道题**。所有集合都在两位数范围内，不能据此证明能外推到三位数或任意数学推理。

下面的独立实现和 `projects/tiny-reasoner/arithmetic.py` 在评分规则上等价。原脚本还会逐题构造三种错误答案，检查严格全对不能被这些错误骗过。

<!-- book:code:design -->
<a name="code-design"></a>

[查看源文件 `design.py`](../../labs/solutions/design.py)

```python
"""9.1 先独立写评分器，再与训练代码对照。这里接收已经按第一枚结束符截断的字符串。"""
import re


def key(a, b):
    """验证 0..99 的整数并返回交换不变的元组。"""
    if any(type(n) is not int or not 0 <= n <= 99 for n in (a,b)):
        raise ValueError("要求两个两位范围内的非负整数")
    return min(a,b), max(a,b)


def grade(a, b, text):
    """输入两操作数和完整答案字符串，返回 (格式, 步骤, 结果, 全对, 奖励)。"""
    key(a,b)
    m = re.fullmatch(r"([0-9])/([01])=([0-9]{3})\$", text)
    if m is None:
        return 0,0,0,0,0.
    carry, digit = divmod(a%10 + b%10, 10)
    trace = int((int(m[1]),int(m[2])) == (digit,carry))
    answer = int(int(m[3]) == a+b)
    return 1, trace, answer, trace*answer, .1+.2*trace+.7*answer
```

**预期输出 · 仅定义，不打印**

计算 27 加 18 时，答案串 5/1=045$ 表示个位为 5、进位为 1、总和为 45。grade 的格式、步骤、结果和全对标记都为 1，奖励也为 1。
<!-- /book -->

`re.fullmatch` 检查整个回答，拒绝多余文本。使用 `[0-9]` 限定这个词表内的数字。`divmod` 同时返回商与余数，它先给进位，字符串却先写个位。分隔符和结束符都要保留。生成端遇到第一枚真实结束符就停止计分，评分函数不负责截去原始词元数组里之后的占位。

<a name="network"></a>

## 1064 万个参数从哪里来

直接复用 [MiniGPT](minigpt.md) 和 [手写解码块](block.md)。六个解码块，特征宽 384，6 个头，每头 64 维。每块有 Q、K、V、O 四张方阵，两次 RMSNorm 和带门控的三张前馈矩阵。前馈中间宽 1024。输入嵌入与输出层不绑权重，没有偏置，RoPE 不增加可训练参数。

| 部件 | 元素数 | 数值 |
|---|---|---:|
| 一层四个投影 | $`4\times384^2`$ | 589824 |
| 一层三个前馈矩阵 | $`3\times384\times1024`$ | 1179648 |
| 一层两次归一化 | $`2\times384`$ | 768 |
| 输入和输出词表 | $`2\times18\times384`$ | 13824 |
| 最后的归一化 | $`384`$ | 384 |

```math
P=6(589824+1179648+768)+13824+384
=10\,635\,648
```

指令批量为 64 时，提示与回答各长 8。编号为 $`[64,16]`$，分数为 $`[64,16,18]`$。回答编号在第 8 到 15 位，使用第 7 到 14 位的分数。每批有 $`64\times8=512`$ 个监督目标。监督端得到完整正确前缀，评估端则从第一个回答词开始自己生成。

<a name="branches"></a>

## 训练分支与可比范围

先在一个种子内训练一份基础模型。从同一个预训练快照各自开始全参 SFT 和 LoRA，不能把全参训练过的结果再交给 LoRA。对齐阶段也分叉，DPO、GRPO 每题 4 条和 8 条都重载同一全参 SFT，参考策略也由它固定得到。

| 分支 | 每步样本 | 外层步数 | 峰值学习率 |
|---|---:|---:|---:|
| 预训练 | 128 条 | 1000 | $`7\times10^{-4}`$ |
| SFT / LoRA 各自 | 64 条 | 200 | $`2\times10^{-4}`$ |
| DPO | 32 对 | 120 | $`2\times10^{-5}`$ |
| GRPO 每题 4 条 | 32 组，共 128 条 | 100 | $`2\times10^{-5}`$ |
| GRPO 每题 8 条 | 16 组，共 128 条 | 100 | $`2\times10^{-5}`$ |

每个分支新建 AdamW，权重衰减 0.01，全局梯度范数上限 1。先线性预热，再按余弦降到峰值的十分之一。预热步数依次为 60、15、10、10。GRPO 每次采完做两遍更新，100 轮对应 200 次优化器更新。各步有放回抽题，表中步数不能直接当成遍历数据集的轮数。

这是按预设配方的比较。DPO 看到人为构造的拒选，GRPO 在线生成并接受程序奖励，它们的输入信息、生成成本和更新次数不同。把结果写成算法在同等算力下的排名，会超出实验设计。

<a name="files"></a>

## 怎样读项目记录

下载练习包，进入解压后的根目录。`projects/tiny-reasoner/` 中，`settings.json` 记录超参数，`train.py` 运行所有分支，`symbols.py` 只供补充诊断使用。每个种子在 `evidence/` 中有同名文件夹。

| 文件 | 可以检查什么 |
|---|---|
| `report.json` | 设备、参数量、父分支、末步验证与测试、训练峰值和时间 |
| `curve.jsonl` | 每行一步。含第 0 步，约每十分之一进度记录验证结果 |
| `predictions.jsonl` | 600 行，逐题保存正确回答和六个分支的贪心输出 |
| `diag-report.json` 与 `diag-curve.jsonl` | 额外的双因素诊断，只有验证集统计 |

无需训练即可在已有 Python 3.10 以上环境中复核文件。下面第一行验证题目与反例，第二行重新判定所有最终输出，核对曲线、父分支和图表数据。没有安装 PyTorch 也可以进行这一步。

```bash
python projects/tiny-reasoner/arithmetic.py
python projects/tiny-reasoner/audit.py
```

<!-- book:result -->
**预期输出 · 摘录**

```text
Data OK: 5050 unique unordered pairs. Three counterexamples per task.
Checked 3 seeds, 18 held-out prediction sets and 12 development-only comparisons.
```

分别摘录两条命令的最后一行。第一条检查数据，第二条核对已有的评测记录。
<!-- /book -->

要检查某个结论，先定位阶段名，再按步数看日志。网页折线是相邻记录的连线。验证值取检查点当下数值，训练值是相邻两个检查点之间的逐步均值。没有第 0 步训练指标的地方显示未记录。每次滑动不需要联网或重新训练。

<a name="capacity"></a>

## 放大到 5 亿参数，需要多少显存

上面的模型有一千多万个参数，主要用来比较学习效果。想估算更大模型的开销，可以固定词表和短序列，只改层数与宽度。另取 24 层、20 个头，特征宽 $`D=1280`$，前馈宽 $`F=3712`$，仍不共享输入与输出权重。把前面表中的数量替换掉。

```math
\begin{aligned}
P_{\rm block}&=4D^2+3DF+2D\\[0pt]
P&=24P_{\rm block}+2\times18D+D\\[0pt]
&=499\,493\,120
\end{aligned}
```

以 [6.5 节](memory.md) 的思路记账。权重、梯度和两个 AdamW 状态都用 FP32，每个参数共 $`4\times4=16`$ 字节。仅这四项就有 $`16P/2^{30}\approx7.44`$ GiB。DPO 若额外保留一份冻结的 FP32 参考模型，还要 $`4P/2^{30}\approx1.86`$ GiB。加起来约 9.30 GiB，为什么实际峰值还能更高？

先检查两列的含义。活跃峰值指训练中张量实际占用的最高值。保留峰值还包括分配器保留以备复用的内存，下面后一列覆盖模型加载和短验证。激活、临时计算结果和优化器中间量都可能挤占空间。两列的峰值不一定发生在同一时刻。

| 分支 | 训练活跃峰值 MiB | 最高保留 MiB |
|---|---:|---:|
| 预训练 | 9591.08 | 10790 |
| 全参 SFT | 9591.08 | 10872 |
| LoRA | 3163.67 | 4482 |
| DPO | 11504.62 | 12902 |
| GRPO 每题 4 条 | 11496.50 | 12992 |
| GRPO 每题 8 条 | 11496.50 | 12992 |

这是一次**只测资源的短流程**。在同一型号 H100 上，把 PyTorch 缓存分配器的额度限制到 14 GiB。各分支只做两次外层更新，批量为 8，DPO 是 8 对，GRPO 每轮一共 8 条。最大保留量 $`12992/1024=12.6875`$ GiB。设备驱动和分配器之外的占用还要单算。测试时最长只有 16 个字符，没在真实 16 GiB 显卡上运行，无法据此推断长上下文大词表模型也能放下。

随书的 `projects/tiny-reasoner/capacity.py` 不带参数时只估算，`--size 1500m` 切换到约 15 亿参数的扩展规格。后者未实测。5 亿参数记录在 `evidence/capacity/`，不含测试集成绩。本章后面的准确率和曲线全部回到原来的小模型。

<a name="practice"></a>

## 复现实验前先区分三个层次

第一层是重新判分，要求同一输出按同一规则得到完全一致的计数。第二层是用小批量和极少更新验证程序能走完，不能用它的成绩当训练结果。第三层才是重新训练。环境差异可能改变结果，尤其是随机采样与低精度运算。重跑产物应写到新目录，不覆盖原始证据。

本版主实验与补充诊断使用单张 NVIDIA H100 PCIe，Python 3.11.18、PyTorch 2.14.1+cu126，模型主参数为 FP32，前向启用 BF16 自动混合精度。没有在其他型号卡上实测耗时。完整命令和可选的云端笔记本见练习包项目说明。

网页写数值版判分，补 `labs/unit/design.py` 后运行 `python -m labs.check design`。构造一个答案最终值正确但步骤错误的例子，另一个只多出一个换行。解释为什么前者得 0.8，后者完全不合格。接下来去 [微调实验](ablation.md) 检查哪些参数真的学到了新写法。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. 28 + 37 输出 5/0=065$，格式正确。严格全对和部分奖励分别是多少？**

- A. 1 和 1
- B. 0 和 0.8
- C. 0 和 0.3

<details>
<summary>核对答案与理由</summary>

**B**　最终值正确但进位不对，只计格式与总和。

</details>

**2. 为什么先把两个操作数排序再作组键？**

- A. 避免交换输入顺序后同一算术题跨集合
- B. 保证每题都有进位
- C. 增加题目总数

<details>
<summary>核对答案与理由</summary>

**A**　加法交换律会造成近乎重复的样本。排序键把这类样本绑在一起。

</details>

**3. GRPO 训练 100 轮，每轮对同批数据更新两遍，实际多少次参数更新？**

- A. 50
- B. 100
- C. 200

<details>
<summary>核对答案与理由</summary>

**C**　每轮生成一次、更新两次，注意分清采样轮数与优化器步数。

</details>
<!-- /book -->

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-design"></a>

#### 手写严格算术判分器

x 与 y 是 0 到 99 的整数。result 是已经解析的 [个位, 进位, 和的百位, 十位, 个位]。各项必须是十进制数字，进位只能是 0 或 1。若格式不合格，四项全为 0。合格给 0.1，前两项匹配再加 0.2，最终总和正确另加 0.7。

- x · 第一个操作数
- y · 第二个操作数
- result · 一个整数列表，长度或数字可能不合法

[步骤正确, 最终值正确, 严格全对, 奖励]，前三项用 0/1。

```python
def solve(x, y, result):
    # 先验证整个列表是否合法。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#design/ide/design)

**步骤误写**

输入　`[28,37,[5,0,0,6,5]]`

输出　`[0,1,0,0.8]`

进位应是 1。

<details>
<summary>逐步提示</summary>

1. 先验证整个列表是否合法。
2. 个位与进位只涉及两个操作数的末位。
3. 最终正确与步骤正确要分别判定。

</details>

<details>
<summary>查看本题 5 组测试</summary>

**步骤误写**

```json
{"input":[28,37,[5,0,0,6,5]],"expected":[0,1,0,0.8]}
```

进位应是 1。

**跨百**

```json
{"input":[99,99,[8,1,1,9,8]],"expected":[1,1,1,1]}
```

总和可能有三位。

**非法进位**

```json
{"input":[1,2,[3,2,0,0,3]],"expected":[0,0,0,0]}
```

格式不合法时不要给结果分。

**缺少一位**

```json
{"input":[4,8,[2,1,1,2]],"expected":[0,0,0,0]}
```

三位答案需要补前导零。

**错十位**

```json
{"input":[6,7,[3,1,0,2,3]],"expected":[1,0,0,0.3]}
```

要保留给正确步骤的部分分。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(x, y, result):
    if len(result)!=5 or result[1] not in (0,1) or any(u<0 or u>9 for u in result):
        return [0,0,0,0]
    u = x%10 + y%10
    a = int(result[:2]==[u%10,u//10])
    b = int(100*result[2]+10*result[3]+result[4]==x+y)
    return [a,b,a*b,.1+.2*a+.7*b]
```

</details>

**完整手写任务**　补全 [labs/unit/design.py](../../labs/unit/design.py)，从 仓库或练习包根目录运行 `python -m labs.check design`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [本书的训练循环](mlp.md)、[MiniGPT](minigpt.md)、[对话标签](sft.md) 和 [评测设计](evaluation.md) 分别对应优化流程、网络、移位和分组。实验数字均来自练习包记录。
- [PyTorch 显存额度](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)、[保留峰值](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_reserved.html) 和 [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 用于区分分配器的上限、缓存与临时张量。资源表来自本章实测。
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html) 用于界定随机种子、硬件和版本的作用。原题、格式、奖励和数据脚本为本项目自建。

<!-- book:footer -->
---

← 上一节 [8.6 数据与评测](evaluation.md)　·　[全书目录](../../README.md#contents)　·　下一节 [9.2 全参微调与 LoRA](ablation.md) →
<!-- /book -->

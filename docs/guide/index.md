# 从零学机器学习

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[从第一节开始](../chapters/axes.md)　·　[打开互动版](https://iur33.github.io/machine-learning-from-scratch/#guide)　·　[练习包说明](../../labs/README.md)

<details>
<summary>本页目录</summary>

- [01　怎样按顺序读完这本书](#path)
- [02　每节怎样才算学会](#practice)
- [03　五次联调，练习怎样接起来](#projects)
- [04　在浏览器里练习](#browser)
- [05　如何判断内容是否可靠](#progress)
- [06　每一节参考了什么](#sources)
- [07　从哪儿找文件](#setup)

</details>
<!-- /book -->

从 [1.1 矩阵、转置与广播](../chapters/axes.md) 开始。第一道题给出两套房的特征，让你同时预测售价和月租。先手算其中一个预测值，再用代码一次算出四个结果。后面学到神经网络时，同样的乘法会出现在每一个全连接层里。

全书 9 章 48 节，按下表顺读。每节都有推导、图解和手写练习。

<!-- book:widget:map -->
**第 1 章　数学与机器学习**　[1.1 矩阵、转置与广播](../chapters/axes.md) · [1.2 概率、似然与 MAP](../chapters/prob.md) · [1.3 Softmax 与交叉熵](../chapters/softmax.md) · [1.4 熵、KL 与知识蒸馏](../chapters/kl.md) · [1.5 分类评估与数据泄漏](../chapters/metric.md) · [1.6 从决策树到 GBDT](../chapters/trees.md)

**第 2 章　神经网络与训练**　[2.1 MLP 与激活函数](../chapters/activations.md) · [2.2 反向传播与计算图](../chapters/bp.md) · [2.3 SGD 到 AdamW](../chapters/adam.md) · [2.4 调度、裁剪与正则化](../chapters/schedule.md) · [2.5 初始化与归一化](../chapters/norm.md) · [2.6 完整训练循环](../chapters/mlp.md)

**第 3 章　空间与序列模型**　[3.1 卷积、池化与残差](../chapters/cnn.md) · [3.2 RNN 与时间反传](../chapters/rnn.md) · [3.3 LSTM 与 GRU](../chapters/gates.md)

**第 4 章　构建 Transformer**　[4.1 Self-Attention](../chapters/attention.md) · [4.2 多头注意力](../chapters/heads.md) · [4.3 因果与填充掩码](../chapters/mask.md) · [4.4 位置编码与 RoPE](../chapters/rope.md) · [4.5 Transformer Block](../chapters/block.md) · [4.6 FlashAttention](../chapters/flash.md)

**第 5 章　语言模型与推理**　[5.1 BPE 与对话模板](../chapters/tokenizer.md) · [5.2 词嵌入与困惑度](../chapters/gpt.md) · [5.3 采样与束搜索](../chapters/decode.md) · [5.4 KV Cache 与 GQA](../chapters/cache.md) · [5.5 从头训练 MiniGPT](../chapters/minigpt.md) · [5.6 语言模型架构与 MoE](../chapters/moe.md)

**第 6 章　微调与训练系统**　[6.1 SFT 与多轮标签](../chapters/sft.md) · [6.2 LoRA](../chapters/lora.md) · [6.3 混合精度训练](../chapters/amp.md) · [6.4 量化、NF4 与 QLoRA](../chapters/quant.md) · [6.5 显存预算与并行](../chapters/memory.md)

**第 7 章　强化学习基础**　[7.1 MDP 与折扣回报](../chapters/mdp.md) · [7.2 价值函数与动态规划](../chapters/bellman.md) · [7.3 从 MC、TD 到 DQN](../chapters/td.md) · [7.4 策略梯度](../chapters/pg.md) · [7.5 Actor-Critic 与 GAE](../chapters/gae.md)

**第 8 章　后训练与对齐**　[8.1 从 TRPO 到 PPO](../chapters/ppo.md) · [8.2 奖励模型与 RLHF](../chapters/rlhf.md) · [8.3 DPO 与偏好数据](../chapters/dpo.md) · [8.4 GRPO 与可验证奖励](../chapters/grpo.md) · [8.5 Dr. GRPO 与 DAPO](../chapters/stability.md) · [8.6 数据与评测](../chapters/evaluation.md)

**第 9 章　项目、诊断与面试**　[9.1 算术推理项目](../chapters/design.md) · [9.2 全参微调与 LoRA](../chapters/ablation.md) · [9.3 对比 DPO 与 GRPO](../chapters/alignment.md) · [9.4 十种训练异常](../chapters/debug.md) · [9.5 面试追问与复盘](../chapters/interview.md)
<!-- /book -->

<a name="path"></a>

## 怎样按顺序读完这本书

读第 1 章时，遇到偏导先问“只改这一个数会怎样”，遇到链式法则就沿计算路径逐段相乘。概率和自然对数从 1.2 开始用，第一次读可以边算边查。

开始前，建议熟悉 Python 的变量、循环、函数和列表，会求一元函数的导数。遇到不熟悉的矩阵记号，可以对照[符号与维度](notation.md)逐个确定行和列。

- **第 1 章，机器学习。** 把样本写成矩阵，学习如何从数据估计参数、计算分类损失，再用没见过的设备检验模型。
- **第 2 至 5 章，深度学习。** 先手算反向传播，写完一个多层感知机的训练循环。再看卷积和循环网络如何处理空间与序列，最后实现自注意力和小型语言模型。
- **第 6 章，微调。** 先确定训练时哪些词参与损失，再学 6.2 的低秩适配（LoRA）。这时你已经知道注意力里的权重在做什么，也能算出增加两个小矩阵后梯度怎样传回去。
- **第 7 至 9 章，强化学习与应用。** 从交卷前要不要检查的例子出发，学习如何估计回报和更新策略。把这些方法用于语言模型后，再用同一批算术题检查训练前后哪些答案发生了变化。

读完一节，先独立完成下面的检查，再点页尾的下一节。

<a name="practice"></a>

## 每节怎样才算学会

先拿 1.1 试一次。遮住答案，算甲房月租，写出两套房对同一权重的贡献，再用代码核对。下面的注意力例子留到读完 4.1 再做。

| 层次 | 亲手完成的动作 | 怎样查错 |
|---|---|---|
| 理解 | 关掉图，自己从定义复算一组数 | 换输入，先预测变化再移动滑块 |
| 网页练习 | 写 `solve`，输入一个自己设计的反例 | 运行单例，再提交全部样例 |
| PyTorch 模块 | 从接口和空函数出发写张量程序 | 对照形状、前向、梯度和边界测试 |
| 独立完成 | 隔一段时间不看答案重写，解释失败原因 | 在本节末尾自行确认 |

例如 [4.1 的手写要求](../chapters/attention.md#practice) 包括从输入生成 Q、K、V，按键位置做归一化，以及验证未来词元不会影响过去。网页分两题检查列表运算，完整模块还要对照自动求导。只会复述公式时，可以把一节留在待练习状态，继续往后读。

<a name="projects"></a>

## 五次联调，练习怎样接起来

这张表供学完相应章节后联调用。初读先跳到下一节，能运行第一题就可以开始。

把多个独立正确的函数拼在一起，常见错误会变成标签错位、掩码用反、缓存重复旋转或梯度流进了不该更新的模型。练习包中的 `labs/mini_projects/` 使用很小的固定张量。完成对应的单节练习后再串联，每个项目都有单独的对照检查。

| 项目 | 接入的模块 | 检查的现象 |
|---|---|---|
| `connect` | [自注意力](../chapters/attention.md) 和 [LoRA](../chapters/lora.md#torch) | 只更新 Q、V 的低秩分支，合并前后输出一致 |
| `stream` | [分组查询缓存](../chapters/cache.md) 与 [多头投影](../chapters/heads.md) | 分块生成和一次处理的输出对应，键值缓存不重复放大 |
| `tune` | [因果掩码](../chapters/mask.md)、[SFT](../chapters/sft.md) 与低秩分支 | 给注意力与前馈投影装适配器，屏蔽填充，只监督回答 |
| `preference` | [序列概率](../chapters/sft.md) 与 [DPO](../chapters/dpo.md) | 只比较同一道题的两条回答，参考模型不更新 |
| `rollout` | [组内优势](../chapters/grpo.md#advantage) 与 [逐词策略损失](../chapters/grpo.md#loss) | 每组单独计算，区分旧策略与参考策略 |

联调通过后，再读三份实测记录。[分组分类](../chapters/metric.md#data) 有 640 行折外预测。[小型 MLP](../chapters/mlp.md#stop) 有逐轮训练和验证曲线。[算术后训练](../chapters/design.md#files) 有三个训练种子、逐题预测、偏好和在线采样对比，以及一次低秩微调失败后的排查。先照着原始记录算指标，再决定证据能支持什么结论。

<a name="browser"></a>

## 在浏览器里练习

浏览器在线版需要先加载网页，单文件版可断网打开，两者的随堂判题都用轻量 Python。装好环境的本地终端可离线跑 PyTorch，Colab 需要联网并使用远端运行环境。浏览器不能直接调用你电脑上安装的包。

| 打开方式 | 断网阅读 | 随堂代码 | 完整 PyTorch 实验 |
|---|---|---|---|
| 在线手册 | 需先联网加载 | 纯 Python | 另开运行环境 |
| 浏览器双击 HTML | 可以 | 纯 Python | 另开运行环境 |
| 本机 Python 终端 | 可读本地文件 | 运行脚本 | 需装好依赖 |
| Colab 笔记本 | 需要联网 | 运行单元格 | 检查环境和数据 |

单文件版无需登录或启动服务。用 `⌘ K` 或 `Ctrl K` 搜索术语、章节号或代码检查点，按 `Esc` 关掉面板。在输入框改一个参数，用 `⌘ Enter` 或 `Ctrl Enter` 运行一例。多行标准输入和输出可以用“自由运行”练习。公式右上方的 TeX 可展开、复制原始 LaTeX。

页面内置的 Python 是精简解释器，适合数字、列表、循环和 `math`。PyTorch 张量与梯度练习放在单独的练习包里。[运行环境](setup.md) 说明两者的边界、怎样看失败提示以及如何导入测试结果。

<!-- book:widget:actions -->
参见[配套练习说明](../../labs/README.md)。
<!-- /book -->

<a name="progress"></a>

## 如何判断内容是否可靠

所有章节均在末尾列出参考论文、公开教材或官方文档，并说明借鉴的具体部分。PyTorch API 链接指向稳定版，2026 年 12 月 31 日核对时为 2.16。实际运行环境的版本见[环境与练习](setup.md#torch)。书中公式、推导、图与讲解采用统一记法。论文约定和框架实现有差异时会分别列出，例如 [GRU 的重置门](../chapters/gates.md#order) 和 [BN 的两种方差](../chapters/norm.md#eval)。要回查某一条结论，可以先复算书中数字，再点开原始出处。查外部文献需要网络，读正文和做网页练习可以完全离线。

本版为 AI 辅助编写的审阅稿。代码自动检查、数学例子的复核、读者独立试做是三件事。网页判题通过表示匹配了有限样例，导入模块测试只记录自测结果，手册不会按浏览时长判定掌握。全书尚未经过独立同行审校。第 9 章的训练是配套教学实验，不能代替你亲自实现或训练的经历。

如果想给原文写批注，请用 Mac 应用或下载后双击打开离线 HTML。选中不懂的文字，点 **写批注**。比如读到“广播”时，可以记下“为什么两套房给月租都减 2？”保存后，点高亮文字就能修改或删除。顶部的“我的批注”支持按原文、问题和章节名搜索，点“回到原文”可以接着读。

网页版保留学习进度、草稿和自检选择。批注只在 Mac 应用和本地打开的离线手册中保存。换浏览器、清理数据或移动 HTML 前，请用“学习进度”导出备份。本地版备份含代码和批注，请留在自己的设备上。

<a name="sources"></a>

## 每一节参考了什么

下拉选择一节，能看到这节的公式依据、代码对照和例题来源。可以先查 4.1，把原论文的点积公式和 PyTorch 的接口约定分别找出来。首次阅读时只要跟着正文复算即可，遇到记号差异再回到这里核对。

试查 1.1，核对数学权重和 `Linear.weight` 的两个轴为何相反。互动版用章节选择器，读 Markdown 时直接查仓库根目录的 `SOURCES.md`。

<!-- book:widget:references -->
[按节查看论文、教材、框架文档及采用的内容](../../SOURCES.md)
<!-- /book -->

<a name="setup"></a>

## 从哪儿找文件

双击成品 HTML 即可阅读和判题。通过 [练习包说明](setup.md#torch) 确认目录结构，通过 [模块自测](setup.md#record) 记录自己完成的项目。在线版页尾可下载离线 HTML，首发版的完整压缩包保留在历史下载页。“反馈本页”会打开 GitHub 反馈表单，提交的内容将公开。请只提供最小算例和卡住的步骤。

<!-- book:footer -->
---

[全书目录](../../README.md#contents)　·　[符号与维度](notation.md)　·　[环境与练习](setup.md)　·　[1.1 矩阵、转置与广播](../chapters/axes.md) →　·　[下载离线版](https://iur33.github.io/machine-learning-from-scratch/downloads/handbook-offline.zip)　·　[提交反馈](https://github.com/iur33/machine-learning-from-scratch/issues/new?template=reading.yml)
<!-- /book -->

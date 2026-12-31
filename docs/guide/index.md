# 从零手写深度学习与大模型后训练

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[从第一节开始](../chapters/axes.md)　·　[打开互动版](https://iur33.github.io/dl-posttraining-handbook/#guide)　·　[练习包说明](../../labs/README.md)

<details>
<summary>本页目录</summary>

- [01　怎么选第一节](#path)
- [02　每节怎样才算学会](#practice)
- [03　五次联调，练习怎样接起来](#projects)
- [04　在浏览器里练习](#browser)
- [05　如何判断内容是否可靠](#progress)
- [06　每一节参考了什么](#sources)
- [07　从哪儿找文件](#setup)

</details>
<!-- /book -->

从一张权重矩阵出发，亲手实现注意力、低秩微调和策略更新，再回到一次真实训练，判断模型究竟学到了什么。全书 9 章 48 节，配有可改数字的图、50 道网页练习和独立的 PyTorch 测试。

<!-- book:widget:map -->
**从低秩适配开始**　[6.2 LoRA](../chapters/lora.md) → [4.1 Self-Attention](../chapters/attention.md) → [4.2 多头注意力](../chapters/heads.md) → [4.3 因果与填充掩码](../chapters/mask.md) → [4.5 Transformer Block](../chapters/block.md) → [6.1 SFT 与多轮标签](../chapters/sft.md)

**顺着数学基础学**　[1.1 矩阵、转置与广播](../chapters/axes.md) → [1.2 概率、似然与 MAP](../chapters/prob.md) → [1.3 Softmax 与交叉熵](../chapters/softmax.md) → [1.4 熵、KL 与知识蒸馏](../chapters/kl.md)，然后按[全书目录](../../README.md#contents)读完其余各节。

**复核一次后训练实验**　[9.1 算术推理项目](../chapters/design.md) → [9.2 全参微调与 LoRA](../chapters/ablation.md) → [9.3 对比 DPO 与 GRPO](../chapters/alignment.md) → [9.4 十种训练异常](../chapters/debug.md) → [9.5 面试追问与复盘](../chapters/interview.md)
<!-- /book -->

<a name="path"></a>

## 怎么选第一节

**一边准备面试一边学**，可以直接读 [LoRA](../chapters/lora.md#rank)。先算两次梯度，再写 [自注意力](../chapters/attention.md) 和 [低秩分支](../chapters/lora.md#exercises)。这两节共用一个小模型。只改查询和值，检查权重冻结、首步梯度和合并输出。遇到转置回 [1.1](../chapters/axes.md#derivative)，遇到分支导数回 [2.2](../chapters/bp.md#fork)，无需把所有传统算法学完才开始。

**从基础顺读**，需要先会 Python 变量、循环、函数和列表。数学只预设会一元函数求导，矩阵形状与条件概率都从小例子讲起。若暂时看不懂张量代码，先在 [符号与维度](notation.md) 把一行数据的位置算对。读完前两章应能独立训练一个多层感知机，再用第三章比较局部窗口和循环状态的限制。

**准备项目复盘**，先合上答案，在 [第 9 章](../chapters/design.md) 写下起点模型、数据切分、训练目标、比较方法和失败案例。说不清哪些参数能更新就回第 6 章，说不清一条回答的梯度从哪里来就查第 7、8 章。最后用 [追问练习](../chapters/interview.md) 检查哪些结论有证据，哪些还只是猜想。

<a name="practice"></a>

## 每节怎样才算学会

| 层次 | 亲手完成的动作 | 怎样查错 |
|---|---|---|
| 理解 | 关掉图，自己从定义复算一组数 | 换输入，先预测变化再移动滑块 |
| 网页练习 | 写 `solve`，输入一个自己设计的反例 | 运行单例，再提交全部样例 |
| PyTorch 模块 | 从接口和空函数出发写张量程序 | 对照形状、前向、梯度和边界测试 |
| 独立完成 | 隔一段时间不看答案重写，解释失败原因 | 在本节末尾自行确认 |

例如 [4.1 的手写要求](../chapters/attention.md#practice) 包括从输入生成 Q、K、V，按键位置做归一化，以及验证未来词元不会影响过去。网页分两题检查列表运算，完整模块还要对照自动求导。只会复述公式时，可以把一节留在待练习状态，继续往后读。

<a name="projects"></a>

## 五次联调，练习怎样接起来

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

单文件版无需登录或启动服务。用 `⌘ K` 或 `Ctrl K` 搜索术语、章节号或代码检查点，按 `Esc` 关掉面板。在输入框改一个参数，用 `⌘ Enter` 或 `Ctrl Enter` 运行一例。多行标准输入和输出可以用“自由运行”练习。公式右上方的 TeX 可展开、复制原始 LaTeX。

页面内置的 Python 是精简解释器，适合数字、列表、循环和 `math`。PyTorch 张量与梯度练习放在单独的练习包里。[运行环境](setup.md) 说明两者的边界、怎样看失败提示以及如何导入测试结果。

<!-- book:widget:actions -->
参见[配套练习说明](../../labs/README.md)。
<!-- /book -->

<a name="progress"></a>

## 如何判断内容是否可靠

所有章节均在末尾列出参考论文、公开教材或官方文档，并说明借鉴的具体部分。PyTorch API 链接指向稳定版，2026 年 12 月 31 日核对时为 2.16。实际运行环境的版本见[环境与练习](setup.md#torch)。书中公式、推导、图与讲解采用统一记法。论文约定和框架实现有差异时会分别列出，例如 [GRU 的重置门](../chapters/gates.md#order) 和 [BN 的两种方差](../chapters/norm.md#eval)。要回查某一条结论，可以先复算书中数字，再点开原始出处。查外部文献需要网络，读正文和做网页练习可以完全离线。

本版为 AI 辅助编写的审阅稿。代码自动检查、数学例子的复核、读者独立试做是三件事。网页判题通过表示匹配了有限样例，导入模块测试只记录自测结果，手册不会按浏览时长判定掌握。全书尚未经过独立同行审校。第 9 章的训练是配套教学实验，不能代替你亲自实现或训练的经历。

学习进度、草稿和自检选择只保存在当前浏览器允许的本地存储中。换浏览器、清理数据或移动 HTML 前，请用“学习进度”导出备份。备份包含你输入的代码，建议只留在自己的设备上。

<a name="sources"></a>

## 每一节参考了什么

下拉选择一节，能看到这节的公式依据、代码对照和例题来源。可以先查 4.1，把原论文的点积公式和 PyTorch 的接口约定分别找出来。首次阅读时只要跟着正文复算即可，遇到记号差异再回到这里核对。

<!-- book:widget:references -->
[按节查看论文、教材、框架文档及采用的内容](../../SOURCES.md)
<!-- /book -->

<a name="setup"></a>

## 从哪儿找文件

双击成品 HTML 即可阅读和判题。通过 [练习包说明](setup.md#torch) 确认目录结构，通过 [模块自测](setup.md#record) 记录自己完成的项目。从页末的“下载”可取得离线单文件和完整压缩包。“反馈本页”会打开 GitHub 反馈表单，提交的内容将公开。请只提供最小算例和卡住的步骤。

<!-- book:footer -->
---

[全书目录](../../README.md#contents)　·　[符号与维度](notation.md)　·　[环境与练习](setup.md)　·　[1.1 矩阵、转置与广播](../chapters/axes.md) →　·　[下载离线版](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/handbook-offline.html)　·　[提交反馈](https://github.com/iur33/dl-posttraining-handbook/issues/new?template=reading.yml)
<!-- /book -->

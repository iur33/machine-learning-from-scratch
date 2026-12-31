# 从零手写深度学习与大模型后训练

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#guide) · [手写练习](../../labs/README.md) <!-- handbook-navigation -->

从一张权重矩阵出发，亲手实现注意力、低秩微调和策略更新，再回到一次真实训练，判断模型究竟学到了什么。全书 9 章 48 节，配有可改数字的图、50 道网页练习和独立的 PyTorch 测试。

<!-- widget:map -->

## 怎么选第一节 {#path}

**一边准备面试一边学**，可以直接读 [LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora/rank)。先算两次梯度，再写 [自注意力](https://iur33.github.io/dl-posttraining-handbook/#attention) 和 [低秩分支](https://iur33.github.io/dl-posttraining-handbook/#lora/ide)。这两节共用一个小模型。只改查询和值，检查权重冻结、首步梯度和合并输出。遇到转置回 [1.1](https://iur33.github.io/dl-posttraining-handbook/#axes/derivative)，遇到分支导数回 [2.2](https://iur33.github.io/dl-posttraining-handbook/#bp/fork)，无需把所有传统算法学完才开始。

**从基础顺读**，需要先会 Python 变量、循环、函数和列表。数学只预设会一元函数求导，矩阵形状与条件概率都从小例子讲起。若暂时看不懂张量代码，先在 [符号与维度](https://iur33.github.io/dl-posttraining-handbook/#notation) 把一行数据的位置算对。读完前两章应能独立训练一个多层感知机，再用第三章比较局部窗口和循环状态的限制。

**准备项目复盘**，先合上答案，在 [第 9 章](https://iur33.github.io/dl-posttraining-handbook/#design) 写下起点模型、数据切分、训练目标、比较方法和失败案例。说不清哪些参数能更新就回第 6 章，说不清一条回答的梯度从哪里来就查第 7、8 章。最后用 [追问练习](https://iur33.github.io/dl-posttraining-handbook/#interview) 检查哪些结论有证据，哪些还只是猜想。

## 每节怎样才算学会 {#practice}

| 层次 | 亲手完成的动作 | 怎样查错 |
|---|---|---|
| 理解 | 关掉图，自己从定义复算一组数 | 换输入，先预测变化再移动滑块 |
| 网页练习 | 写 `solve`，输入一个自己设计的反例 | 运行单例，再提交全部样例 |
| PyTorch 模块 | 从接口和空函数出发写张量程序 | 对照形状、前向、梯度和边界测试 |
| 独立完成 | 隔一段时间不看答案重写，解释失败原因 | 在本节末尾自行确认 |

例如 [4.1 的手写要求](https://iur33.github.io/dl-posttraining-handbook/#attention/practice) 包括从输入生成 Q、K、V，按键位置做归一化，以及验证未来词元不会影响过去。网页分两题检查列表运算，完整模块还要对照自动求导。只会复述公式时，可以把一节留在待练习状态，继续往后读。

## 五次联调，练习怎样接起来 {#projects}

把多个独立正确的函数拼在一起，常见错误会变成标签错位、掩码用反、缓存重复旋转或梯度流进了不该更新的模型。练习包中的 `labs/mini_projects/` 使用很小的固定张量。完成对应的单节练习后再串联，每个项目都有单独的对照检查。

| 项目 | 接入的模块 | 检查的现象 |
|---|---|---|
| `connect` | [自注意力](https://iur33.github.io/dl-posttraining-handbook/#attention) 和 [LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora/torch) | 只更新 Q、V 的低秩分支，合并前后输出一致 |
| `stream` | [分组查询缓存](https://iur33.github.io/dl-posttraining-handbook/#cache) 与 [多头投影](https://iur33.github.io/dl-posttraining-handbook/#heads) | 分块生成和一次处理的输出对应，键值缓存不重复放大 |
| `tune` | [因果掩码](https://iur33.github.io/dl-posttraining-handbook/#mask)、[SFT](https://iur33.github.io/dl-posttraining-handbook/#sft) 与低秩分支 | 给注意力与前馈投影装适配器，屏蔽填充，只监督回答 |
| `preference` | [序列概率](https://iur33.github.io/dl-posttraining-handbook/#sft) 与 [DPO](https://iur33.github.io/dl-posttraining-handbook/#dpo) | 只比较同一道题的两条回答，参考模型不更新 |
| `rollout` | [组内优势](https://iur33.github.io/dl-posttraining-handbook/#grpo/advantage) 与 [逐词策略损失](https://iur33.github.io/dl-posttraining-handbook/#grpo/loss) | 每组单独计算，区分旧策略与参考策略 |

联调通过后，再读三份实测记录。[分组分类](https://iur33.github.io/dl-posttraining-handbook/#metric/data) 有 640 行折外预测。[小型 MLP](https://iur33.github.io/dl-posttraining-handbook/#mlp/stop) 有逐轮训练和验证曲线。[算术后训练](https://iur33.github.io/dl-posttraining-handbook/#design/files) 有三个训练种子、逐题预测、偏好和在线采样对比，以及一次低秩微调失败后的排查。先照着原始记录算指标，再决定证据能支持什么结论。

## 在浏览器里练习 {#browser}

单文件版无需登录或启动服务。用 `⌘ K` 或 `Ctrl K` 搜索术语、章节号或代码检查点，按 `Esc` 关掉面板。在输入框改一个参数，用 `⌘ Enter` 或 `Ctrl Enter` 运行一例。多行标准输入和输出可以用“自由运行”练习。公式右上方的 TeX 可展开、复制原始 LaTeX。

页面内置的 Python 是精简解释器，适合数字、列表、循环和 `math`。PyTorch 张量与梯度练习放在单独的练习包里。[运行环境](https://iur33.github.io/dl-posttraining-handbook/#setup) 说明两者的边界、怎样看失败提示以及如何导入测试结果。

<!-- widget:actions -->

## 如何判断内容是否可靠 {#progress}

所有章节均在末尾列出参考论文、公开教材或官方文档，并说明借鉴的具体部分。PyTorch API 链接指向稳定版，2026 年 12 月 31 日核对时为 2.16。实际运行环境的版本见[环境与练习](https://iur33.github.io/dl-posttraining-handbook/#setup/torch)。书中公式、推导、图与讲解采用统一记法。论文约定和框架实现有差异时会分别列出，例如 [GRU 的重置门](https://iur33.github.io/dl-posttraining-handbook/#gates/order) 和 [BN 的两种方差](https://iur33.github.io/dl-posttraining-handbook/#norm/eval)。要回查某一条结论，可以先复算书中数字，再点开原始出处。查外部文献需要网络，读正文和做网页练习可以完全离线。

本版为 AI 辅助编写的审阅稿。代码自动检查、数学例子的复核、读者独立试做是三件事。网页判题通过表示匹配了有限样例，导入模块测试只记录自测结果，手册不会按浏览时长判定掌握。全书尚未经过独立同行审校。第 9 章的训练是配套教学实验，不能代替你亲自实现或训练的经历。

学习进度、草稿和自检选择只保存在当前浏览器允许的本地存储中。换浏览器、清理数据或移动 HTML 前，请用“学习进度”导出备份。备份包含你输入的代码，建议只留在自己的设备上。

## 每一节参考了什么 {#sources}

下拉选择一节，能看到这节的公式依据、代码对照和例题来源。可以先查 4.1，把原论文的点积公式和 PyTorch 的接口约定分别找出来。首次阅读时只要跟着正文复算即可，遇到记号差异再回到这里核对。

<!-- widget:references -->

## 从哪儿找文件 {#setup}

双击成品 HTML 即可阅读和判题。通过 [练习包说明](https://iur33.github.io/dl-posttraining-handbook/#setup/torch) 确认目录结构，通过 [模块自测](https://iur33.github.io/dl-posttraining-handbook/#setup/record) 记录自己完成的项目。从页末的“下载”可取得离线单文件和完整压缩包。“反馈本页”会打开 GitHub 反馈表单，提交的内容将公开。请只提供最小算例和卡住的步骤。

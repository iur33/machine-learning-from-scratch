<h1>
  <picture>
    <source media="(max-width: 640px)" srcset="docs/images/cover-compact.svg">
    <img src="docs/images/cover.svg" width="100%" alt="从零学机器学习 · Machine Learning from Scratch">
  </picture>
</h1>

<p align="center">
  <a href="https://iur33.github.io/machine-learning-from-scratch/" title="阅读全书、操作交互图、保存学习进度"><img src="docs/images/actions/read.svg" width="42%" alt="在线互动阅读版"></a>
  <a href="https://iur33.github.io/machine-learning-from-scratch/#axes/ide" title="从第 1.1 节开始，在浏览器中编写和提交代码"><img src="docs/images/actions/practice.svg" width="25%" alt="手写判题"></a>
  <a href="https://iur33.github.io/machine-learning-from-scratch/downloads/handbook-offline.zip" title="下载 ZIP，解压后双击 HTML 即可阅读与判题"><img src="docs/images/actions/offline.svg" width="28%" alt="下载离线版"></a>
</p>

## 写在前面

《从零学机器学习》共 9 章 48 节。从[第 1.1 节](docs/chapters/axes.md)开始，用两套房的数据手算一次预测。沿着[全书目录](#contents)往下读，你会遇到三个问题。

- **机器学习（ML）**　160 台设备各测量 4 次，得到 640 条记录。把这些记录随机分成训练集和验证集，能知道模型在新设备上表现如何吗？[第 1.5 节](docs/chapters/metric.md)讲清楚数据泄漏，再用[分组分类实验](projects/grouped-table/README.md)核对每一条预测。
- **深度学习（DL）**　“小猫钻进纸箱，它睡着了。”读到“它”时，模型怎样从前文找到“小猫”？在[第 4.1 节](docs/chapters/attention.md)手算一张注意力表，用 PyTorch 写出一个注意力头，再到[第 6.2 节](docs/chapters/lora.md)试着只训练两个小矩阵。
- **强化学习（RL）**　答完题后，直接交卷的回报为 1，检查再交的期望回报为 1.3。模型该怎样调整检查的概率？[第 7.4 节](docs/chapters/pg.md)带你推导策略梯度。[第 9.3 节](docs/chapters/alignment.md)再对照实验记录，看看训练后哪些题改对了，哪些又改错了。

在目录中点节名，可以直接在 GitHub 阅读推导、插图和代码。每节开头的“手写练习”可跳到题目，提示和答案默认折叠。想在正文里改代码、看输出，可以先[试运行 1.1 的切片例子](https://iur33.github.io/machine-learning-from-scratch/#axes/layout/example)。要做练习，点目录右侧的“判题”。

[学习指南](docs/guide/index.md)　·　[数学符号表](docs/guide/notation.md)　·　[练习环境](docs/guide/setup.md)　·　[参考资料](SOURCES.md)

<a name="contents"></a>

## 📚 全书目录

[数学与机器学习](#chapter-1) · [神经网络](#chapter-2) · [空间与序列](#chapter-3) · [Transformer](#chapter-4) · [语言模型](#chapter-5) · [微调](#chapter-6) · [强化学习](#chapter-7) · [后训练](#chapter-8) · [项目与面试](#chapter-9)

<a name="chapter-1"></a>

### 第 1 章　数学与机器学习

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [1.1　矩阵、转置与广播](docs/chapters/axes.md) | 为什么同一层的权重在推导和 PyTorch 中会差一个转置？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#axes/ide) |
| [1.2　条件概率、似然与 MAP](docs/chapters/prob.md) | 三次投掷得到两次正面，为什么两种估计会给出不同的概率？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#prob/ide) |
| [1.3　Softmax 与多分类交叉熵](docs/chapters/softmax.md) | 把一个分数调高，为什么其余各类的梯度也会变？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#softmax/ide) |
| [1.4　熵、KL 散度与知识蒸馏](docs/chapters/kl.md) | 交换两个分布，为什么惩罚会变？蒸馏时温度起什么作用？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#kl/ide) |
| [1.5　分类评估、阈值与数据泄漏](docs/chapters/metric.md) | 同一台设备的数据同时进训练集和验证集，分数还可信吗？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#metric/ide) |
| [1.6　决策树、随机森林与 GBDT](docs/chapters/trees.md) | 从五个样本里找到一个切点，再看下一棵树应该学什么。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#trees/ide) |

<a name="chapter-2"></a>

### 第 2 章　神经网络与训练

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [2.1　MLP 与激活函数](docs/chapters/activations.md) | 两个线性层叠在一起与一个线性层有什么区别？门控增加了什么？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#activations/ide) |
| [2.2　反向传播与计算图](docs/chapters/bp.md) | 一个输入流向两条支路，梯度回到输入时该怎样合并？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#bp/ide) |
| [2.3　从梯度下降到 AdamW](docs/chapters/adam.md) | 手算一步参数更新，区分 L2 惩罚和解耦权重衰减。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#adam/ide) |
| [2.4　学习率、梯度裁剪与正则化](docs/chapters/schedule.md) | 为什么要在更新前统计所有参数的梯度范数？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#schedule/ide) |
| [2.5　初始化与三种归一化](docs/chapters/norm.md) | 圈出 BatchNorm、LayerNorm 和 RMSNorm 各自使用的元素。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#norm/ide) |
| [2.6　用 PyTorch 写完训练循环](docs/chapters/mlp.md) | 按样本数汇总损失，找回验证集表现最好的一轮。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#mlp/ide) |

<a name="chapter-3"></a>

### 第 3 章　空间与序列模型

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [3.1　卷积、池化、感受野与残差](docs/chapters/cnn.md) | 两个池化窗口选中了同一个最大值，梯度该写到哪里？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#cnn/ide) |
| [3.2　RNN 与时间反向传播](docs/chapters/rnn.md) | 从第六步往回追，解释早期状态的影响为什么会衰减。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#rnn/ide) |
| [3.3　LSTM、GRU 与长程依赖](docs/chapters/gates.md) | 遗忘门固定为 0.9，六步后直接路径保留多少梯度？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#gates/ide) |

<a name="chapter-4"></a>

### 第 4 章　构建 Transformer

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [4.1　Self-Attention 自注意力](docs/chapters/attention.md) | 从两个词的手算例子出发，实现 Q、K、V 投影和一个注意力头。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#attention/ide) |
| [4.2　多头注意力与张量拆分](docs/chapters/heads.md) | 拆头又合并后，怎样验证每个特征仍属于原来的词？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#heads/ide) |
| [4.3　因果掩码与填充](docs/chapters/mask.md) | 为什么整行都被遮住时，Softmax 可能产生 NaN？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#mask/ide) |
| [4.4　位置编码与 RoPE](docs/chapters/rope.md) | 把查询和键的位置同时加一，旋转后的内积会变吗？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#rope/ide) |
| [4.5　Transformer Block](docs/chapters/block.md) | 顺着两条残差路径，核对归一化和前馈层的计算顺序。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#block/ide) |
| [4.6　FlashAttention 与分块计算](docs/chapters/flash.md) | 不保存完整的分数矩阵，怎样分块算出同一个加权平均？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#flash/ide) |

<a name="chapter-5"></a>

### 第 5 章　语言模型与推理

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [5.1　字节对编码与对话模板](docs/chapters/tokenizer.md) | 手写一次不重叠合并，再检查切分边界和特殊词元。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#tokenizer/ide) |
| [5.2　词嵌入、自回归与困惑度](docs/chapters/gpt.md) | 同一个词出现两次，嵌入表中的哪一行收到梯度？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#gpt/ide) |
| [5.3　温度、Top-k、Top-p 与束搜索](docs/chapters/decode.md) | 累计概率刚跨过阈值时，最后一个词是否保留？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#decode/ide) |
| [5.4　KV Cache 与分组查询](docs/chapters/cache.md) | 预填充和逐词解码分别读写哪些键和值？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#cache/ide) |
| [5.5　拼装并预训练 MiniGPT](docs/chapters/minigpt.md) | 输入和目标错开一位，最后一个位置的预测由谁监督？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#minigpt/ide) |
| [5.6　模型配置与混合专家网络](docs/chapters/moe.md) | 从路由分数选出两个专家，算出这次前向传播的输出。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#moe/ide) |

<a name="chapter-6"></a>

### 第 6 章　微调与训练系统

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [6.1　SFT 与多轮对话标签](docs/chapters/sft.md) | 只训练最后一轮回答时，哪些位置可见，哪些位置计算损失？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#sft/ide) |
| [6.2　LoRA 低秩适配](docs/chapters/lora.md) | 从矩阵的秩开始，手算两次反传，核对合并前后的输出。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#lora/ide) |
| [6.3　混合精度训练](docs/chapters/amp.md) | 为什么要先还原缩放后的梯度，再做裁剪？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#amp/ide) |
| [6.4　分块量化、NF4 与 QLoRA](docs/chapters/quant.md) | 一个离群值会改变同一块里哪些参数的还原结果？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#quant/ide) |
| [6.5　训练与推理的显存预算](docs/chapters/memory.md) | 分开估算权重、梯度、优化器状态和推理缓存。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#memory/ide) |

<a name="chapter-7"></a>

### 第 7 章　强化学习基础

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [7.1　MDP、轨迹与折扣回报](docs/chapters/mdp.md) | 同一条路径的发生概率和折扣回报分别怎样算？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#mdp/ide) |
| [7.2　价值函数与 Bellman 方程](docs/chapters/bellman.md) | 已知两个动作的价值，怎样得到当前策略的状态价值？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#bellman/ide) |
| [7.3　从 MC、TD 到 DQN](docs/chapters/td.md) | 同一条经历，用真实回报和后继状态估计会得到什么更新？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#td/ide) |
| [7.4　策略梯度与 REINFORCE](docs/chapters/pg.md) | 减去状态基线后，为什么期望梯度可以保持不变？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#pg/ide) |
| [7.5　Actor-Critic 与 GAE](docs/chapters/gae.md) | 正常继续、真正终止、外部截断，哪一步该停止递推？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#gae/ide) |

<a name="chapter-8"></a>

### 第 8 章　后训练与对齐

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [8.1　从 TRPO 到 PPO](docs/chapters/ppo.md) | 概率比越过上界，为什么负优势样本仍可能有梯度？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#ppo/ide) |
| [8.2　偏好、奖励模型与 RLHF](docs/chapters/rlhf.md) | 采样、打分、更新三个阶段，各自需要哪些模型？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#rlhf/ide) |
| [8.3　DPO 直接偏好优化](docs/chapters/dpo.md) | 两条回答的概率都下降，偏好损失为什么还会变小？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#dpo/ide) |
| [8.4　GRPO 与可验证奖励](docs/chapters/grpo.md) | 同一问题的所有回答得分相同，还能得到什么学习信号？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#grpo/ide) |
| [8.5　Dr. GRPO、DAPO 与训练稳定性](docs/chapters/stability.md) | 逐回答平均和逐词元平均怎样改变长短回答的权重？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#stability/ide) |
| [8.6　训练数据、pass@k 与评测](docs/chapters/evaluation.md) | 五条候选里两条正确，不放回抽两条，至少命中一次的概率是多少？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#evaluation/ide) |

<a name="chapter-9"></a>

### 第 9 章　项目、诊断与面试

| 章节 | 要解决的问题 | 动手 |
|---|---|---|
| [9.1　设计一项算术推理实验](docs/chapters/design.md) | 总和正确、进位错误的答案，部分奖励和严格判分分别是多少？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#design/ide) |
| [9.2　排查全参微调与 LoRA 的差距](docs/chapters/ablation.md) | 用四组对照拆开学习率和字元增量的交互效应。 | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#ablation/ide) |
| [9.3　逐题比较 DPO 与 GRPO](docs/chapters/alignment.md) | 在同一批测试题上，哪些题改对了，哪些题又改错了？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#alignment/ide) |
| [9.4　十种训练异常](docs/chapters/debug.md) | 看到损失为 NaN、显存上涨或动作概率不一致，第一步查什么？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#debug/ide) |
| [9.5　七组面试追问](docs/chapters/interview.md) | 从手写模块到判断实验结论，怎样讲清依据和适用范围？ | [判&nbsp;题](https://iur33.github.io/machine-learning-from-scratch/#interview/ide) |

[回到目录 ↑](#contents)

## 🧑‍💻 从一段代码到一个项目

[环境与练习包](docs/guide/setup.md)说明怎样检查 Python 环境、读懂判题结果和保存进度。浏览器里的 50 道小题使用 MicroPython，可以输入、运行和提交代码。完整张量运算与梯度检查使用 [PyTorch 练习包](labs/README.md)，普通练习只需 CPU。

想直接试 PyTorch，可以打开 [1.1 广播与矩阵乘法](https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/axes.ipynb)或 [1.3 Softmax 与梯度](https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/softmax.ipynb)。在 Colab 里选中代码，按 `Shift + Enter` 运行。Mac 用户也可以[构建本机版](CONTRIBUTING.md#mac-pytorch)，直接在手册的代码框和“自由运行”里使用本机的 PyTorch。

| 练习路线 | 怎样检查自己的实现 |
|---|---|
| [自注意力](docs/chapters/attention.md) → [低秩适配](docs/chapters/lora.md) → [组合两层](labs/mini_projects/connect.py) | 只训练查询和值投影的适配器，比较合并权重前后的输出 |
| [因果掩码](docs/chapters/mask.md) → [缓存](docs/chapters/cache.md) → [分块生成](labs/mini_projects/stream.py) | 把整段输入和逐步生成的结果逐位比较 |
| [监督微调](docs/chapters/sft.md) → [接入 LoRA](labs/mini_projects/tune.py) | 保留上下文，只在回答位置计算损失 |
| [DPO](docs/chapters/dpo.md) → [比较长短回复](labs/mini_projects/preference.py) | 检查填充位和无效位置有没有进入整句对数概率 |
| [GRPO](docs/chapters/grpo.md) → [分组计算策略损失](labs/mini_projects/rollout.py) | 检查不同题目的奖励是否混在一起，验证同分组和长度掩码 |

三份配套项目都保留了复核程序和实验记录。先用已有数据核算结果，无需重新训练。

- [分组分类](projects/grouped-table/README.md)　检查 160 个设备组的五折划分，重算 640 行折外预测的指标。
- [小型神经网络](projects/toy-mlp/README.md)　对照训练曲线，检查早停和参数恢复。
- [算术后训练](projects/tiny-reasoner/README.md)　对照六个分支、三个训练种子的 10,800 条预测。各个分支使用同一批 600 道测试题。

## 📥 在线阅读与下载

| 入口 | 使用方式 |
|---|---|
| [在线互动手册](https://iur33.github.io/machine-learning-from-scratch/) | 搜索章节、调整图示、查看 LaTeX 源码、做题并保存进度 |
| [离线版 ZIP](https://iur33.github.io/machine-learning-from-scratch/downloads/handbook-offline.zip) | 解压后双击 `从零学机器学习.html`，断网仍可阅读、运行 Python 和判题 |
| [PyTorch 练习包](https://iur33.github.io/machine-learning-from-scratch/downloads/pytorch-labs.zip) | 解压到新目录，内含手写接口、测试、参考实现和实验记录 |
| [最新 GitHub 版源码与图文](https://github.com/iur33/machine-learning-from-scratch/archive/refs/heads/main.zip) | 从根目录的 README.md 进入，适合在支持 GitHub 数学语法的阅读器中打开 |
| [v0.9.0-rc 首发下载页](https://github.com/iur33/machine-learning-from-scratch/releases/tag/v0.9.0-rc) | 保留首发时的书名、各版文件和校验清单 |

用 Mac 应用或双击打开离线 HTML 时，选中一句话或一段代码，点 **写批注**，就能把疑问记在原文旁。点高亮文字可以修改或删除。顶部的 **我的批注** 可以搜索笔记、跳回原文。

在线版、离线 HTML 和 Mac 应用各自保存记录。换浏览器、移动文件或升级前，先在“学习进度”里导出备份，再到新位置导入。网页版只保存学习进度和草稿。批注只随本地版的备份转移，请保留原备份。

<details>
<summary>预览互动版的自注意力示例</summary>

[![第 4.1 节。选中“它”，查看它从四个词中读取信息的权重。](docs/images/attention.png)](https://iur33.github.io/machine-learning-from-scratch/#attention)

</details>

## 📎 来源、勘误与许可

[逐节参考资料](SOURCES.md)列出每节采用的论文、公开教材和框架文档，并说明借鉴之处。书中使用自建例子和教学实验。算术项目的结果只适用于书中列出的训练设置。

本书由 AI 辅助编写，目前为公开审阅稿，尚待独立同行审校与读者完整试学。如果遇到推导跳步、代码问题或图文不符，欢迎[提交反馈](https://github.com/iur33/machine-learning-from-scratch/issues/new?template=reading.yml)。请写明章节号、最小输入与预期结果，并移除个人信息。

[验证记录](VERIFICATION.md) · [勘误](ERRATA.md) · [参与编写与构建](CONTRIBUTING.md) · [自动检查](https://github.com/iur33/machine-learning-from-scratch/actions/workflows/checks.yml)

© 2026 iur33。原创代码采用 [MIT](LICENSE)，原创图文采用 [CC BY-SA 4.0](LICENSE-DOCS)。[署名与许可范围](COPYING.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

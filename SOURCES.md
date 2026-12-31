# 资料来源与使用范围

每一节列出所用的公式、算法、实现约定或实验依据。题目、数值例子和教学图由本书另行设计。外部文献需联网查看。网页手册的「学习指南 → 每一节参考了什么」提供相同的分节索引。

PyTorch API 链接采用稳定版入口，2026 年 12 月 31 日核对时指向 2.16。该入口会更新。练习实际测试的版本为 2.5.1 和 2.14.1。复现实验请看各项目中记录的版本。

## 第 1 章　数学与机器学习

### [1.1　矩阵、转置与广播](docs/chapters/axes.md)

- [《动手学深度学习》线性代数](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) 介绍了行与列的内积、转置和按轴求和。可以对照本节先算一个位置、再写整张表的过程。
- [《动手学深度学习》线性回归](https://zh.d2l.ai/chapter_linear-regression/linear-regression.html) 介绍了房价预测、权重、偏置和平方损失。本节自编了两套房的数据，同时算售价和月租，方便区分样本和任务。
- [PyTorch 张量入门](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) 演示怎样从列表创建张量、查看形状和按下标取值。可以先对照甲房的三个特征，比较取一行和保留一行的区别。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 给出每个输出占一行的权重存储方式，以及输入、输出的形状。
- [PyTorch 广播语义](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) 说明怎样从最后一维开始对齐。可以用本节两种偏置形状对照检查。

### [1.2　概率、似然与 MAP](docs/chapters/prob.md)

- [《动手学深度学习》概率与统计](https://d2l.ai/chapter_preliminaries/probability.html) 与 [线性回归](https://d2l.ai/chapter_linear-regression/linear-regression.html) 分别用于条件概率、期望和高斯似然对应的平方损失。
- [Stanford CS229 讲义](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) 讨论线性回归的概率解释与逻辑回归。这里额外区分了理论噪声、拟合残差和偏置惩罚。
- [StatLect 的 Beta 分布](https://www.statlect.com/probability-distributions/beta-distribution) 给出密度、均值和伯努利观测下的参数更新，供复核交互图的两条曲线。

### [1.3　Softmax 与交叉熵](docs/chapters/softmax.md)

- [《动手学深度学习》Softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html) 从类别似然推到交叉熵和梯度。本节增加同一组数字的雅可比核对。
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用来区分类别编号、概率目标、归约和类别权重。遇到三维张量时尤其要看类别轴。
- [Stanford CS229 讲义](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) 从指数族角度解释多分类逻辑回归，可用来进一步理解为什么用分数差描述概率比。

### [1.4　熵、KL 与知识蒸馏](docs/chapters/kl.md)

- [《动手学深度学习》熵、交叉熵与 KL](https://d2l.ai/chapter_mdl-information-theory/mdl-information-theory.html) 用于信息量、期望和交叉熵分解。这里另用支持集把零概率情况写出。
- [Hinton 等，Distilling the Knowledge in a Neural Network，§2](https://arxiv.org/pdf/1503.02531) 说明温度、软目标和高温时的梯度缩放。本节按中心化分数补出一阶展开。
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) 用来核对对数输入、参数方向与按批归约。

### [1.5　分类评估与数据泄漏](docs/chapters/metric.md)

- [scikit-learn 分类指标](https://scikit-learn.org/stable/modules/model_evaluation.html) 用于精确率、召回率、F1 和 ROC 的定义。本节从每次横向移动的面积推导两两比较。
- [交叉验证指南](https://scikit-learn.org/stable/modules/cross_validation.html) 和 [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) 用于选择分组与分层策略。各折实际类别数来自练习包。
- [常见错误与建议](https://scikit-learn.org/stable/common_pitfalls.html) 用于检查何时拟合预处理器，特别是流水线中训练折与验证折的分工。

### [1.6　从决策树到 GBDT](docs/chapters/trees.md)

- [scikit-learn 决策树](https://scikit-learn.org/stable/modules/tree.html) 介绍节点准则、加权目标和停止条件。[集成方法](https://scikit-learn.org/stable/modules/ensemble.html) 用于比较随机森林与梯度提升。
- [XGBoost 原论文，§2](https://arxiv.org/pdf/1603.02754) 给出二阶展开与正则化叶值。本节只取一片叶子复算。
- [CatBoost 原论文，§3–4](https://arxiv.org/pdf/1706.09516) 区分有序类别统计和有序提升，两者应结合不同的泄漏路径阅读。

## 第 2 章　神经网络与训练

### [2.1　MLP 与激活函数](docs/chapters/activations.md)

- [《动手学深度学习》多层感知机](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html) 用于连续仿射层合并与激活函数的动机。
- [GELU 原论文](https://arxiv.org/pdf/1606.08415) 和 [Searching for Activation Functions](https://arxiv.org/pdf/1710.05941) 分别给出高斯门和 Swish 的形式。这里对比同一负输入的局部导数。
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) 提供门控前馈层与相近参数预算的比较方式。[第 4.5 节](docs/chapters/block.md) 会把它接到残差分支上。

### [2.2　反向传播与计算图](docs/chapters/bp.md)

- [《动手学深度学习》前向传播、反向传播和计算图](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) 用于计算图、缓存和反向复用的基本框架。两组整数网络用于逐位置核对。
- [PyTorch Autograd 机制](https://docs.pytorch.org/docs/stable/notes/autograd.html) 解释前向保存的张量、计算图重建和不可导点的处理。
- [PyTorch 雅可比与海森矩阵教程](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html) 说明 $Jv$、$J^\top u$ 和多方向向量化。建议先在纸上把输入、输出数量分别标出来。

### [2.3　SGD 到 AdamW](docs/chapters/adam.md)

- [Sutskever 等关于初始化和动量的研究](https://www.cs.toronto.edu/~hinton/absps/momentum.pdf) 与 [PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) 用于区分速度、动量缓冲和 Nesterov 约定。
- [Adam，算法 1](https://arxiv.org/pdf/1412.6980) 和 [Decoupled Weight Decay Regularization](https://arxiv.org/pdf/1711.05101) 提供偏差修正与解耦的依据。这里固定同一零任务梯度展示差异。
- [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 用于核对更新次序和稳定项位置。[PyTorch NAdam](https://docs.pytorch.org/docs/stable/generated/torch.optim.NAdam.html) 用于加练的动量日程与累计乘积。

### [2.4　调度、裁剪与正则化](docs/chapters/schedule.md)

- [大批量训练中的逐渐预热](https://arxiv.org/pdf/1706.02677) 与 [SGDR](https://arxiv.org/pdf/1608.03983) 分别提供预热动机和周期内的余弦形式。本节只用一次衰减，不执行重启。
- [Pascanu 等关于循环网络训练困难的论文](https://proceedings.mlr.press/v28/pascanu13.html) 给出梯度爆炸与范数裁剪的关系。[PyTorch 梯度裁剪](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) 用于核对全局范数及原位修改。
- [Dropout 论文](https://jmlr.org/papers/v15/srivastava14a.html) 讨论随机子网络。本节把缩放放在训练期，便于与 PyTorch 代码对照。

### [2.5　初始化与归一化](docs/chapters/norm.md)

- [Glorot 与 Bengio](https://proceedings.mlr.press/v9/glorot10a.html) 和 [He 等，§2.2](https://arxiv.org/pdf/1502.01852) 用于比较前后向尺度与整流单元下的二阶矩。
- [Batch Normalization](https://arxiv.org/pdf/1502.03167)、[Layer Normalization](https://arxiv.org/pdf/1607.06450)、[RMSNorm](https://arxiv.org/pdf/1910.07467) 是三种统计规则的原始出处。
- [PyTorch BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) 用于核对输入轴、前向与滚动方差。[LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) 和 [RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) 用于核对末轴和稳定项。

### [2.6　完整训练循环](docs/chapters/mlp.md)

- [PyTorch 训练循环教程](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) 用于前向、更新与验证的分工。这里补了不等长尾批与早停回滚。
- [保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) 解释为何保存最佳权重时要独立复制，以及继续训练还需要哪些状态。
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html) 用于界定固定种子的作用。曲线和数值来自练习包 `projects/toy-mlp/report.json`，采用单线程 CPU 和 PyTorch 2.5.1。

## 第 3 章　空间与序列模型

### [3.1　卷积、池化与残差](docs/chapters/cnn.md)

- [《动手学深度学习》图像卷积](https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html) 与 [池化](https://d2l.ai/chapter_convolutional-neural-networks/pooling.html) 用于滑动窗口和通道直觉。[PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) 用于核方向与尺寸约定。
- [Distill 的感受野推导](https://distill.pub/2019/computing-receptive-fields/) 展示单路径的递推和多路径网络里的对齐问题。
- [Deep Residual Learning，§3](https://arxiv.org/pdf/1512.03385) 区分恒等捷径和投影捷径，图中三层导数例子用于展示其适用边界。

### [3.2　RNN 与时间反传](docs/chapters/rnn.md)

- [《动手学深度学习》BPTT](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) 用于时间展开、共享权重和截断反传。本节将分支梯度落实到行样本矩阵。
- [Pascanu、Mikolov 与 Bengio](https://proceedings.mlr.press/v28/pascanu13.html) 分析长路径的消失、爆炸和梯度裁剪。图中零状态例子用于区分数值和导数。
- [PyTorch RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) 用于对照输入布局、两个偏置和全序列输出。测试把两份偏置相加来匹配手写形式。

### [3.3　LSTM 与 GRU](docs/chapters/gates.md)

- [《动手学深度学习》门控循环网络](https://d2l.ai/chapter_recurrent-modern/lstm.html) 用于 LSTM 的记忆状态、门和计算顺序。[Cho 等的编码器与解码器论文](https://arxiv.org/pdf/1406.1078) 提供早期 GRU 的候选构造。
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) 和 [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) 用于权重次序、额外偏置及重置门实现差异。这里用两维坐标交换构造可验算的反例。

## 第 4 章　构建 Transformer

### [4.1　Self-Attention](docs/chapters/attention.md)

- [Vaswani 等，Attention Is All You Need，§3.2.1–3.2.3](https://arxiv.org/pdf/1706.03762#page=4) 给出了缩放点积、方差动机与解码器掩码。本节补出逐分量的反向传播。
- [Harvard NLP，The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) 展示了打分、遮挡、归一化和取值的代码顺序。这里单独保留一个注意力头，去掉随机失活以便手算。
- [斯坦福 CS336，Assignment 1 实现接口](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/adapters.py) 将缩放点积和多头投影分开检查。本节参考这种拆法设计网页题和完整模块，测试数据独立编写。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用于核对存储方向、掩码语义及单元测试的参照输出。

句子、热力图、手算数字均为教学示例，图中的权重没有从真实语言模型中提取。

### [4.2　多头注意力](docs/chapters/heads.md)

- [Attention Is All You Need，§3.2.2](https://arxiv.org/pdf/1706.03762#page=5) 提供独立投影、按头拼接和总宽度固定的配置。上面的两坐标例子用来解释共用权重的限制。
- [The Annotated Transformer，Multi-Headed Attention](https://nlp.seas.harvard.edu/annotated-transformer/) 提供把头维并入批量计算的实现思路。本节用带编号的输入单独检查换轴。
- [PyTorch 的张量视图](https://docs.pytorch.org/docs/stable/tensor_view.html) 解释步幅、非连续视图和重排时可能发生的复制。

### [4.3　因果与填充掩码](docs/chapters/mask.md)

- [Transformer 原论文，§3.1 与 §3.2.3](https://arxiv.org/pdf/1706.03762#page=4) 说明解码器中遮挡未来位置和错位预测的配合。
- [PyTorch 缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 与 [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) 用来核对两套布尔参数的语义。空行置零是本节显式实现的约定。
- [Hugging Face 的缓存说明](https://huggingface.co/docs/transformers/en/cache_explanation) 解释新查询和历史键拼接后为何有不同的长度。

### [4.4　位置编码与 RoPE](docs/chapters/rope.md)

- [Attention Is All You Need，§3.5](https://arxiv.org/pdf/1706.03762#page=6) 给出加性正弦与余弦编码。这里补出固定平移与线性变换的关系。
- [RoFormer，§3.2](https://arxiv.org/pdf/2104.09864) 给出二维旋转和高维扩展。本节把列向量的旋转改写为逐坐标代码。
- [Position Interpolation](https://arxiv.org/abs/2306.15595) 讨论通过位置插值和额外训练扩展上下文。它涉及新的位置映射与验证条件，不由上面的内积恒等式自动保证。

### [4.5　Transformer Block](docs/chapters/block.md)

- [原始 Transformer，§3.1 和 §3.3](https://arxiv.org/pdf/1706.03762#page=3) 提供注意力、逐位置前馈层和残差的基本组合。这里用单向解码器教学。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/pdf/2002.04745) 分析了特定初始化及理论假设下归一化位置与梯度的关系。
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) 给出门控前馈形式和匹配参数预算的比较方法。[RMSNorm 原论文](https://arxiv.org/pdf/1910.07467) 解释去掉中心化的归一化形式。

### [4.6　FlashAttention](docs/chapters/flash.md)

- [FlashAttention，算法 1 和定理 1](https://arxiv.org/pdf/2205.14135#page=5) 给出分块、归一化和读写分析。本节使用未归一化分子来推导。
- [FlashAttention-2，§3](https://arxiv.org/pdf/2307.08691) 讨论减少非矩阵乘法运算和调整并行方式。这里没有复刻 GPU 内核。
- [PyTorch 缩放点积注意力接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用于检查功能和区分具体后端选择。

## 第 5 章　语言模型与推理

### [5.1　BPE 与对话模板](docs/chapters/tokenizer.md)

- [Sennrich 等，子词单元与稀有词](https://arxiv.org/pdf/1508.07909) 解释用相邻合并学习子词的动机。字节起点和并列约定由本节明确指定。
- [Hugging Face LLM Course，BPE](https://huggingface.co/learn/llm-course/chapter6/5) 参考了频数统计、学习和应用合并规则的分步顺序。
- [Transformers 对话模板指南](https://huggingface.co/docs/transformers/en/chat_templating) 用于核对生成提示、特殊符号和重复添加的问题。实际语料的边界仍须用选定模型的分词器检查。

### [5.2　词嵌入与困惑度](docs/chapters/gpt.md)

- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) 用来核对编号、权重形状、填充行和按频率缩放的例外。
- [动手学深度学习，语言模型与数据集](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html) 提供条件分解和序列窗口的讲解顺序。
- [Hugging Face 的困惑度评测说明](https://huggingface.co/docs/transformers/en/perplexity) 说明固定上下文和滑窗计分的影响。这里补了不等长批次不能直接平均的反例。

### [5.3　采样与束搜索](docs/chapters/decode.md)

- [Holtzman 等，The Curious Case of Neural Text Degeneration](https://arxiv.org/pdf/1904.09751) 提出核采样，关注按分布动态确定候选集合。
- [Transformers 生成策略](https://huggingface.co/docs/transformers/en/generation_strategies) 用于区分贪心、抽样和束搜索。本节给出确定的过滤次序方便复算。
- [动手学深度学习，束搜索](https://zh.d2l.ai/chapter_recurrent-modern/beam-search.html) 说明保留有限个候选前缀与完整搜索的关系。

### [5.4　KV Cache 与 GQA](docs/chapters/cache.md)

- [Hugging Face，How caching works](https://huggingface.co/docs/transformers/en/cache_explanation) 说明每层缓存、增量输入和注意力掩码长度。
- [GQA 原论文，§2](https://arxiv.org/pdf/2305.13245) 给出多头、多查询与分组查询的关系。本节用相邻头映射说明一份缓存的具体读取顺序。
- [PyTorch 缩放点积注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 的参考描述用于核对分组头的展开。教学代码自己显式构造非方阵掩码。

### [5.5　从头训练 MiniGPT](docs/chapters/minigpt.md)

- [Stanford CS336，Assignment 1](https://github.com/stanford-cs336/assignment1-basics) 提供将分词、模型、优化和实验拆开验收的思路，本节另建小词表和算术任务。
- [LLaMA，§2.2](https://arxiv.org/pdf/2302.13971) 说明前置归一化、SwiGLU 和旋转位置编码的组合。
- [PyTorch ModuleList](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html) 与 [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用于核对参数注册、分数输入和标签形状。参数量由随书实现逐项计算。

### [5.6　语言模型架构与 MoE](docs/chapters/moe.md)

- [GPT-2 文档](https://huggingface.co/docs/transformers/en/model_doc/gpt2) 与 [LLaMA 论文](https://arxiv.org/pdf/2302.13971) 用于对照位置处理和解码器块的差异。
- [Mixtral of Experts](https://arxiv.org/pdf/2401.04088) 说明稀疏前馈专家及每词路由。本节的三个标量专家是为求导而设的例子。
- [Switch Transformers](https://arxiv.org/abs/2101.03961) 讨论单专家路由和负载平衡。阅读时注意其门值定义与本节入选后归一化的区别。

## 第 6 章　微调与训练系统

### [6.1　SFT 与多轮标签](docs/chapters/sft.md)

- [InstructGPT 论文，第 3 节](https://arxiv.org/abs/2203.02155) 说明示范数据在训练链条中的角色。这里把示范缩成了可手算的短序列。
- [Transformers 对话模板](https://huggingface.co/docs/transformers/en/chat_templating) 用于核对角色、特殊词与生成提示的处理。
- [TRL 的 SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) 区分只监督补全与只监督助手。使用自动助手掩码前，核查模板是否能返回相应区间。
- [PyTorch 交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 用于核对整数标签的忽略与归约约定。

### [6.2　LoRA](docs/chapters/lora.md)

- [Hu 等，LoRA，§4 与 §7](https://arxiv.org/pdf/2106.09685#page=4) 介绍了对更新量进行低秩参数化、缩放、初始化和投影层选择。秩的分解示例与两次梯度验算为本节自拟。
- [Microsoft LoRA，Linear 的实现](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py) 用于对照两次投影、缩放和合并方向。本节改用单独的推理副本，避免切换模式时就地改变训练权重。
- [Hugging Face PEFT，LoRA 初始化和目标模块](https://huggingface.co/docs/peft/en/developer_guides/lora) 用于区分常用默认初始化、原论文设置和其他初始化选项。本节只讨论基础缩放，其他变体要重新核对缩放规则。
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) 与 [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 分别用于核对权重的存储方向、任务梯度与解耦衰减的区别。

### [6.3　混合精度训练](docs/chapters/amp.md)

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) 的第 3 节区分高精度权重副本、损失缩放和算术精度。
- [PyTorch 的 AMP 说明](https://docs.pytorch.org/docs/stable/amp.html) 用于核对算子自动转换、下溢和缩放倍数的适用范围。
- [PyTorch 混合精度示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 用于核对梯度累积、还原、裁剪和更新的先后次序。上面额外考虑了每个微批有效标签数不同的情况。

下一节把「用什么类型做乘法」和「怎样把一大批权重存小」分开，进入 [量化与 QLoRA](docs/chapters/quant.md)。

### [6.4　量化、NF4 与 QLoRA](docs/chapters/quant.md)

- [QLoRA 原论文，第 3 节](https://arxiv.org/abs/2305.14314) 是 NF4、双重量化的比例和分页优化器的依据。
- [Transformers 的 bitsandbytes 说明](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) 用来区分四位量化类型、计算类型和嵌套量化选项。
- [PEFT 量化训练指南](https://huggingface.co/docs/peft/en/developer_guides/quantization) 用来核查低位基座训练准备和目标层。第 9 章实测使用普通 LoRA，没有把本节的估计当作四位训练成绩。

### [6.5　显存预算与并行](docs/chapters/memory.md)

- [ZeRO 原论文](https://arxiv.org/abs/1910.02054) 用于核对三种状态的分片顺序及通信取舍。
- [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/distributed/fsdp.fully_shard.html) 说明参数组、聚合时机和重新分片。
- [PyTorch 激活检查点](https://docs.pytorch.org/docs/stable/utils/checkpoint.html) 与 [CUDA 内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) 分别支撑重算和内存统计的边界。
- [QLoRA](https://arxiv.org/abs/2305.14314) 用于检查四位索引之外的尺度。上面的两种模型配置都是估算题，不代表某个产品的实际占用。

## 第 7 章　强化学习基础

### [7.1　MDP 与折扣回报](docs/chapters/mdp.md)

- [David Silver，第 2 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-2-mdp.pdf) 用于核对马尔可夫性、回报与状态的定义。
- [Spinning Up 的强化学习基本概念](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) 用于轨迹分解与有限、无限时域的区别。
- [Gymnasium 的时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 用于区分真正终止、环境内时限和外部截断。交卷例子为本章自建。

### [7.2　价值函数与动态规划](docs/chapters/bellman.md)

- [David Silver，第 2 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-2-mdp.pdf) 用于条件期望与 Bellman 方程的几种写法。
- [第 3 讲，动态规划](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-3-planning-by-dynamic-programming-.pdf) 用于策略迭代、价值迭代和收缩性质。交卷例子额外展示了一个折扣临界点。

### [7.3　从 MC、TD 到 DQN](docs/chapters/td.md)

- [David Silver，第 4 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-4-model-free-prediction-.pdf) 与 [第 5 讲](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-5-model-free-control-.pdf) 用于区分预测、控制、同策略和异策略。
- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) 引出经验回放和神经网络逼近。
- [PyTorch 的 DQN 教程](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) 用于目标网络、按动作取值与平滑 L1 的实现。这里单独抽出了最易错的目标和损失两步。

### [7.4　策略梯度](docs/chapters/pg.md)

- [David Silver，策略梯度](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-7-policy-gradient-methods.pdf) 用于从一步选择走到多步控制。
- [Spinning Up，策略优化的推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) 用于轨迹对数概率、因果性与基线。这里额外保留了起点折扣的外层幂。
- [Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于核对采样、策略更新与独立价值回归的顺序。

### [7.5　Actor-Critic 与 GAE](docs/chapters/gae.md)

- [GAE 原论文，第 3 节](https://arxiv.org/abs/1506.02438) 用于多步残差、加权展开以及偏差与方差的讨论。
- [Gymnasium 时间边界指南](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 用于区分终止与外部截断。这里给出两个独立掩码和重置前的价值输入。
- [Spinning Up，基础策略梯度](https://spinningup.openai.com/en/latest/algorithms/vpg.html) 用于演员与评论家的目标分工。

## 第 8 章　后训练与对齐

### [8.1　从 TRPO 到 PPO](docs/chapters/ppo.md)

- [TRPO 原论文](https://arxiv.org/abs/1502.05477) 用于策略改进关系、状态分布替代及实际约束求解。
- [PPO 原论文，第 3 节](https://arxiv.org/abs/1707.06347) 与 [Spinning Up 的 PPO 说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 用于裁剪目标、分段解释与 KL 监控。
- [DeepSeekMath，第 4 节](https://arxiv.org/abs/2402.03300) 使用了上面的非负 KL 样本形式。训练中的采样条件见 [GRPO](docs/chapters/grpo.md)。

### [8.2　奖励模型与 RLHF](docs/chapters/rlhf.md)

- [InstructGPT，训练方法与附录](https://arxiv.org/abs/2203.02155) 提供示范、偏好排序、奖励拟合与 PPO 训练的实际流程。
- [DPO 原论文，第 3 节](https://arxiv.org/abs/2305.18290) 用于核对 Bradley–Terry 偏好似然、奖励平移和 KL 正则的约定。
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) 讨论代理奖励与更可靠评价分离的现象。本节的长短回答对照是诊断设计。

### [8.3　DPO 与偏好数据](docs/chapters/dpo.md)

- [Direct Preference Optimization，第 4 节与附录](https://arxiv.org/abs/2305.18290) 用于带 KL 的目标、最优分布和偏好似然。
- [TRL 的 DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) 用于核对偏好数据列、参考模型与监控量。练习采用标准 Sigmoid 损失。
- [SimPO](https://arxiv.org/abs/2405.14734) 作为长度归一化和不同奖励定义的对照阅读。上面的数值反例和梯度内积分析可以独立复算。

### [8.4　GRPO 与可验证奖励](docs/chapters/grpo.md)

- [DeepSeekMath，第 4.1 节](https://arxiv.org/abs/2402.03300) 是组相对更新、结果监督与参考项的来源。
- [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) 讨论按回答长度和组内标准差加权的后果。
- [TRL 的 GRPOTrainer](https://huggingface.co/docs/trl/en/grpo_trainer) 用于对照多种损失归约和日志口径。这里显式写出自己的选项，不依赖某一版的默认值。

### [8.5　Dr. GRPO 与 DAPO](docs/chapters/stability.md)

- [Understanding R1-Zero-Like Training，第 3 节](https://arxiv.org/abs/2503.20783) 用于分析回答长度和题目标准差造成的不同权重。
- [DAPO 原论文，第 3 节](https://arxiv.org/abs/2503.14476) 用于拆开裁剪、动态采样、逐词目标与超长处理。上限 100 的函数是便于手算的示例。
- [TRL 的 GRPO 配置与计算说明](https://huggingface.co/docs/trl/en/grpo_trainer) 用于对照归约选项和奖励缩放。第 9 章的主实验只比较了组大小，未运行整套 Dr. GRPO 或 DAPO。

### [8.6　数据与评测](docs/chapters/evaluation.md)

- [Evaluating Large Language Models Trained on Code，第 2.1 节](https://arxiv.org/abs/2107.03374) 用于 pass@k 的组合估计与独立采样条件。
- [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) 用于位置、冗长度和裁判偏差的检查设计。
- [SciPy 的 bootstrap 参考](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) 用于核对配对重采样与百分位法的区别。练习手写百分位区间，未调用库的默认区间算法。

## 第 9 章　项目、诊断与面试

### [9.1　算术推理项目](docs/chapters/design.md)

- [本书的训练循环](docs/chapters/mlp.md)、[MiniGPT](docs/chapters/minigpt.md)、[对话标签](docs/chapters/sft.md) 和 [评测设计](docs/chapters/evaluation.md) 分别对应优化流程、网络、移位和分组。实验数字均来自练习包记录。
- [PyTorch 显存额度](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)、[保留峰值](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_reserved.html) 和 [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 用于区分分配器的上限、缓存与临时张量。资源表来自本章实测。
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html) 用于界定随机种子、硬件和版本的作用。原题、格式、奖励和数据脚本为本项目自建。

### [9.2　全参微调与 LoRA](docs/chapters/ablation.md)

- 训练代码的 `adapters`、`check_cache` 和 `stage`，补充实现 `symbols.py`，以及三个种子的 `report.json` 和 `diag-report.json` 是本节数字的直接依据。
- [LoRA 原论文](https://arxiv.org/abs/2106.09685) 用于低秩参数化与冻结基座的定义。这里的目标层、低秩规模和字元实验是本项目的选择。
- [PyTorch 内存统计](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) 用于区分张量活跃量和分配器预留量。

### [9.3　对比 DPO 与 GRPO](docs/chapters/alignment.md)

- 直接证据来自 `projects/tiny-reasoner/evidence/` 的三个独立训练记录目录。`train.py` 中的 `dpo_readout`、`group_step` 和 `evaluate` 定义了指标。`audit.py` 负责离线核验和导图。
- [DPO](https://arxiv.org/abs/2305.18290) 与 [DeepSeekMath](https://arxiv.org/abs/2402.03300) 提供目标函数。本项目的短程算术任务没有重复论文中的模型规模和数据。
- [本书 8.6 节](docs/chapters/evaluation.md) 提供逐题配对的统计单位与重采样方法。

### [9.4　十种训练异常](docs/chapters/debug.md)

- 真实条目可在 `evidence/314159/curve.jsonl` 对照 `lora`、`dpo` 和 `grpo4`，训练值按窗口均值汇报，验证值直接读检查点。没有假设本项目经历了全部十种异常。
- [PyTorch AMP 用例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 与 [CUDA 内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) 用于检查缩放和内存生命周期。
- [DAPO](https://arxiv.org/abs/2503.14476) 与 [奖励模型过度优化研究](https://arxiv.org/abs/2210.10760) 提供探索不足、组内信号与代理奖励的背景。

### [9.5　面试追问与复盘](docs/chapters/interview.md)

- [Mitchell 等，Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) 提供预期用途、评测数据、指标与局限的报告框架。本节仅取其中几项，用于检验项目陈述是否有足够证据。

- [自注意力](docs/chapters/attention.md)、[LoRA](docs/chapters/lora.md) 与 [多轮 SFT](docs/chapters/sft.md) 各自有独立手算和实现测试。
- [PPO](docs/chapters/ppo.md)、[DPO](docs/chapters/dpo.md) 与 [GRPO](docs/chapters/grpo.md) 的出处和边界条件在对应章节列出。本页的七组问题是围绕书中实现设计的模拟追问，不代表某家公司的真实题库。
- [实验复盘](docs/chapters/alignment.md) 与 [异常诊断](docs/chapters/debug.md) 可用于核对项目数字、原始记录和仍未验证的解释。返回 [学习指南](docs/guide/index.md) 可查看练习包和参考目录。

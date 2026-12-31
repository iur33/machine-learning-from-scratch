# 从零手写深度学习与大模型后训练 · 练习包

这份练习包与手册里的 48 节一一对应。先完成一个模块，再让几个模块一起工作，最后用已有的实验记录判断模型在哪些题上发生了变化。不需要下载任何模型或语料。网页里的小题在浏览器内运行，这里的张量与梯度检查使用完整的 PyTorch。

解压后请在包含 `labs/` 和 `projects/` 的目录打开终端。升级时把新包解压到新目录，以免覆盖自己的代码。命令中的 `python` 指向已有的兼容环境。先用下面两行确认解释器版本和参考程序能运行。

```bash
python -c "import sys, torch; print(sys.version, torch.__version__)"
python -m labs.check all --answers
```

`-m` 按模块名从当前目录运行程序，`all` 选择全书，`--answers` 指定参考实现。共 56 项数值与行为测试，看到 `OK` 说明这套环境可用。两套已测试的组合是 Python 3.10.21 配 PyTorch 2.5.1，以及 Python 3.11.18 配 PyTorch 2.14.1。普通练习只需 CPU 和 PyTorch。若没有兼容环境，请参考 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)。

### 用现有环境或单独安装

若上面两条检查通过，直接开始手写。若还缺依赖，先切到自己的 Python 3.10 及以上开发环境，再在当前目录选择下列命令中的一条。若需要特定 CPU 或 GPU 版本，先按 PyTorch 的官方说明装好相应版本。

```bash
python -m pip install -e .
python -m pip install -e ".[table]"
```

第一行只装本书的 Python 练习及 PyTorch 依赖。第二行额外安装 NumPy 和 scikit-learn，供复现表格分类训练使用。`-e` 表示可编辑安装，改动当前目录的函数会立即生效。只读正文或运行三个 `audit.py` 无需安装这些包。

原创代码按 [MIT](https://github.com/iur33/dl-posttraining-handbook/blob/main/LICENSE) 发布。教材、题面和原创插图按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans) 发布。© 2026 iur33。见[许可和署名说明](https://github.com/iur33/dl-posttraining-handbook/blob/main/COPYING.md)。

## 第一条路线，先写 LoRA 和 Self-Attention

1. 打开 `labs/unit/lora.py`，完成 `LoRALinear`。先冻结基座，写出两次投影，再推导有效权重。先在纸上预测零初始化会让哪一方第一步梯度为零。
2. 打开 `labs/unit/attention.py`。用线性层生成 Q、K、V，通过矩阵相乘、遮挡与归一化实现单头前向。避免调用已经封装好的注意力。先检查权重，再看输出，最后验证因果性与梯度。
3. 打开 `labs/mini_projects/connect.py`。用自己的前两个模块，给查询和值投影各装一个适配器。复制一份推理模型并合并权重。修改一次低秩因子再测试，排除“初值刚好为零所以一致”的情况。

每写完一个文件就检查一次。去掉 `--answers` 后，程序默认检查你的实现。第三行还依赖前两项。

```bash
python -m labs.check lora
python -m labs.check attention
python -m labs.check connect
```

碰到 `NotImplementedError`，按报错里的文件名找还空着的函数。若提示形状不匹配，先标明哪些轴是样本、头、位置、特征。若数值不同，先检查第一处差异，再缩小输入。题目允许看测试。参考答案集中在 `labs/solutions/`，建议独立写完一遍再对照。

## 其他模块怎么找

以下每行的短名按节号排列。例如第 4 章第 3 节对应 `labs/unit/mask.py`，用 `python -m labs.check mask` 检查。

| 章 | 文件短名 |
|---|---|
| 1 数学与机器学习 | `axes` · `prob` · `softmax` · `kl` · `metric` · `trees` |
| 2 神经网络与训练 | `activations` · `bp` · `adam` · `schedule` · `norm` · `mlp` |
| 3 空间与序列模型 | `cnn` · `rnn` · `gates` |
| 4 构建 Transformer | `attention` · `heads` · `mask` · `rope` · `block` · `flash` |
| 5 语言模型与推理 | `tokenizer` · `gpt` · `decode` · `cache` · `minigpt` · `moe` |
| 6 微调与训练系统 | `sft` · `lora` · `amp` · `quant` · `memory` |
| 7 强化学习基础 | `mdp` · `bellman` · `td` · `pg` · `gae` |
| 8 后训练与对齐 | `ppo` · `rlhf` · `dpo` · `grpo` · `stability` · `evaluation` |
| 9 项目、诊断与面试 | `design` · `ablation` · `alignment` · `debug` · `interview` |

每节都提供接口与输入约定。用到其他模块时，先查看文件开头的 `import`。例如要写解码器块，请先完成拆头、掩码和旋转位置编码。`python -m labs.check all` 会检查全部手写模块和联调项目，首次解压后有待补的空函数是预期行为。

## 把模块接起来

五个项目放在 `labs/mini_projects/`，也用 `python -m labs.check 项目短名`。例如 `python -m labs.check stream` 检查缓存和投影。这些题检验的是接口之间的约定。

| 短名 | 先完成 | 对照试验 |
|---|---|---|
| `connect` | `attention`、`lora` | 只训练 Q、V 的低秩分支，两次合并互不影响 |
| `stream` | `heads`、`mask`、`rope`、`cache` | 按 2、1、3 个词分块输入，和整段 6 个词的因果前向及梯度比较 |
| `tune` | `heads`、`mask`、`rope`、`block`、`minigpt`、`lora`、`sft` | 两层各装五个低秩分支，改变填充词，检查监督位置、有效分数和首步梯度 |
| `preference` | `sft`、`dpo` | 对长短不同的两条回复逐词计分，逐题比较间隔，参考模型无梯度 |
| `rollout` | `grpo` | 不同提示分别归一化，保留等分组，核对实际裁剪比例、KL 和策略梯度 |

## 怎样判断推导算对了

先在纸上写出一个坐标的梯度。用下面的命令核对。第一行只看 4.1，第二行核对七节里的 33 个坐标，均在 CPU 上使用双精度。可以不打开整份答案。

```bash
python -m labs.gradients attention
python -m labs.gradients all --step 1e-5
```

每行有三列导数。第一列来自例题，第二列由 PyTorch 对随书参考代码求导，第三列只用标量写出前向，分别把当前坐标加、减一个很小的量，求输出差再除以两倍步长。`--step` 控制每次移动的距离。默认值是十万分之一。步长太大时函数弯曲会干扰估计，太小又容易在相减时丢失精度。

可以把 `attention` 换成 `softmax`、`lora`、`pg`、`ppo`、`dpo`、`grpo`。4.1 选第二行第一个输出作标量。6.2 分两次显示 A 和 B。8.1 先把负平均损失还原成收益之和，再和书里的斜率表比较。8.4 固定采样结果，只在已选词的对数概率上做扰动。这里核对的是某个点的局部导数，不能证明所有输入上的实现都正确。

## 把结果带回网页

单节通过后加 `--record` 可生成 `模块自测.json`。在手册“学习进度”中选择“导入模块自测”。反复导入同一节不会重复计数。阅读、自行确认独立完成、网页判题和 PyTorch 自测分开记录。

```bash
python -m labs.check lora --record
python -m labs.check attention --record
```

使用 `--record 文件名.json` 可指定另一份记录。只会合并格式正确的旧清单。参考答案与联调项目不能单独生成章节通过记录。清单只含通过的短名，可以自行修改，适合个人学习，不能用作考核凭据。

## 复现实验或复核判题

下面三行只核对已有数据和结果，使用 Python 标准库，不训练模型。各项目的 `README.md` 另列训练方法与适用边界。

```bash
python projects/grouped-table/audit.py
python projects/toy-mlp/audit.py
python projects/tiny-reasoner/audit.py
```

- `projects/grouped-table/` 有 640 行重复测量和 5 折分组验证的逐行预测。
- `projects/toy-mlp/` 有早停的 43 轮损失曲线。可以先找验证损失最低点，再和停止轮对比。
- `projects/tiny-reasoner/` 有两位数加法数据生成器、三个种子的训练记录和验证集诊断，还有可选的云端笔记本。先分清严格正确、仅答案正确和奖励三种信号。

`labs/test_handbook.py` 检查两节样章和首次联调，`labs/test_course.py` 检查其余单节，`labs/test_links.py` 检查后四次联调。`python -m labs.mutations.test_mutations` 先跑正确实现，再在内存里逐一引入 65 种错误，要求测试中的断言能指出错误，导入失败和程序崩溃均不算检测成功。这些检查不能覆盖所有可能输入。

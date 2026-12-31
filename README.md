# 从零手写深度学习与大模型后训练

**[在线阅读与判题](https://iur33.github.io/dl-posttraining-handbook/)**　·　[单文件离线版](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/handbook-offline.html)　·　[PyTorch 练习](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/pytorch-labs.zip)　·　[图文 Markdown](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/handbook-markdown.zip)　·　[完整下载](https://github.com/iur33/dl-posttraining-handbook/releases/tag/v0.9.0-rc)

给一个已经训练过的注意力层装上两块小矩阵，为什么更新第一步时，只有其中一块收到非零的损失梯度？明明奖励在上涨，为什么模型答对的题反而少了？

这本手册从能在纸上算完的例子出发。你会亲手写出自注意力和低秩适配，把它们接进一个小型语言模型，再逐题检查监督微调和强化学习改变了哪些答案。

**v0.9.0-rc · 公开审阅稿**　[学习指南](https://iur33.github.io/dl-posttraining-handbook/#guide) · [符号与维度](https://iur33.github.io/dl-posttraining-handbook/#notation) · [练习说明](labs/README.md) · [逐节来源](SOURCES.md) · [验证记录](VERIFICATION.md)

## 直接开始

第一次来，可以从 [6.2 LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora) 手算一次更新，或打开 [4.1 自注意力](https://iur33.github.io/dl-posttraining-handbook/#attention)，改动一个词，看它怎样影响别的词。然后进入 [Self-Attention 判题页](https://iur33.github.io/dl-posttraining-handbook/#attention/ide)，先用自己的输入运行，再提交检查。

[![自注意力一节的交互图。选中一个词，追踪查询、键和值如何组成输出。](docs/images/attention.png)](https://iur33.github.io/dl-posttraining-handbook/#attention)

**想离线用**，下载 [handbook-offline.html](https://github.com/iur33/dl-posttraining-handbook/releases/download/v0.9.0-rc/handbook-offline.html) 后双击。里面有全部 9 章 48 节、公式字体、59 张可操作的图、代码编辑器、MicroPython 和配套练习包。无需登录、启动服务器或安装 Python。打开外部文献需要联网。完整包中的同一份 HTML 使用中文文件名。

| 想解决的问题 | 先试一次 | 验收方式 |
|---|---|---|
| 矩阵一转置就看不懂 | [1.1 矩阵与广播](https://iur33.github.io/dl-posttraining-handbook/#axes) → [1.3 Softmax](https://iur33.github.io/dl-posttraining-handbook/#softmax) → [2.2 反向传播](https://iur33.github.io/dl-posttraining-handbook/#bp) | 写出每个轴的含义，手算一个分支梯度 |
| 要写 Self-Attention 和 LoRA | [6.2 LoRA](https://iur33.github.io/dl-posttraining-handbook/#lora) → [4.1 自注意力](https://iur33.github.io/dl-posttraining-handbook/#attention) → [接入投影层](labs/mini_projects/connect.py) | 只让查询和值的适配器可训练，比较合并前后的输出 |
| 要讲清后训练项目 | [9.1 实验设计](https://iur33.github.io/dl-posttraining-handbook/#design) → [9.3 逐题对照](https://iur33.github.io/dl-posttraining-handbook/#alignment) → [9.5 面试追问](https://iur33.github.io/dl-posttraining-handbook/#interview) | 找一题从对变错的输出，说明哪些结论有数据支持 |

## 目录

| 章节 | 从哪里读起 | 读完动手做什么 |
|---|---|---|
| 1　数学与机器学习 · 6 节 | [形状与转置](https://iur33.github.io/dl-posttraining-handbook/#axes)、[条件概率](https://iur33.github.io/dl-posttraining-handbook/#prob)、[分类评估](https://iur33.github.io/dl-posttraining-handbook/#metric) | [按设备分组做五折验证](projects/grouped-table/README.md)，找出预处理泄漏 |
| 2　神经网络与训练 · 6 节 | [激活函数](https://iur33.github.io/dl-posttraining-handbook/#activations)、[AdamW](https://iur33.github.io/dl-posttraining-handbook/#adam)、[归一化](https://iur33.github.io/dl-posttraining-handbook/#norm) | [训练 MLP](projects/toy-mlp/README.md)，恢复验证损失最低的参数 |
| 3　空间与序列模型 · 3 节 | [卷积和残差](https://iur33.github.io/dl-posttraining-handbook/#cnn)、[时间反传](https://iur33.github.io/dl-posttraining-handbook/#rnn)、[门控](https://iur33.github.io/dl-posttraining-handbook/#gates) | 追踪感受野和循环状态的梯度 |
| 4　构建 Transformer · 6 节 | [注意力](https://iur33.github.io/dl-posttraining-handbook/#attention)、[掩码](https://iur33.github.io/dl-posttraining-handbook/#mask)、[旋转位置编码](https://iur33.github.io/dl-posttraining-handbook/#rope) | 拼成[解码器块](labs/unit/block.py)，检查未来词元能否影响过去 |
| 5　语言模型与推理 · 6 节 | [分词](https://iur33.github.io/dl-posttraining-handbook/#tokenizer)、[缓存](https://iur33.github.io/dl-posttraining-handbook/#cache)、[MiniGPT](https://iur33.github.io/dl-posttraining-handbook/#minigpt) | [分块生成](labs/mini_projects/stream.py)，和整段计算逐位核对 |
| 6　微调与训练系统 · 5 节 | [监督微调](https://iur33.github.io/dl-posttraining-handbook/#sft)、[量化](https://iur33.github.io/dl-posttraining-handbook/#quant)、[显存](https://iur33.github.io/dl-posttraining-handbook/#memory) | [接入 LoRA](labs/mini_projects/tune.py)，只监督回答位置 |
| 7　强化学习基础 · 5 节 | [状态与回报](https://iur33.github.io/dl-posttraining-handbook/#mdp)、[策略梯度](https://iur33.github.io/dl-posttraining-handbook/#pg)、[优势估计](https://iur33.github.io/dl-posttraining-handbook/#gae) | 分清真正终止和时间截断，算出每一步的优势 |
| 8　后训练与对齐 · 6 节 | [PPO](https://iur33.github.io/dl-posttraining-handbook/#ppo)、[DPO](https://iur33.github.io/dl-posttraining-handbook/#dpo)、[GRPO](https://iur33.github.io/dl-posttraining-handbook/#grpo) | [比较长短回复](labs/mini_projects/preference.py)，[按题归一化奖励](labs/mini_projects/rollout.py) |
| 9　项目、诊断与面试 · 5 节 | [实测曲线](projects/tiny-reasoner/README.md)、[失败诊断](https://iur33.github.io/dl-posttraining-handbook/#debug) | 重算 10,800 条预测，解释同一批题上改对与改错的数量 |

<details>
<summary>为什么保留了一次几乎全错的微调？</summary>

在同一批 600 道两位数加法题上，从三个不同随机种子训练的小模型出发，固定原有参数、只训练低秩分支的那组实验分别严格答对 0、1、1 题。检查新符号和学习率后，后续组合在验证集上的表现大幅改变。这两组数字来自不同评测集，不能直接相减。详见 [9.2 对照实验](https://iur33.github.io/dl-posttraining-handbook/#ablation)和[原始记录的核查方法](projects/tiny-reasoner/README.md)。

</details>

## 怎样写代码

1. **网页练习**有 50 题。手写判题模式会按题目给出的参数顺序调用 `solve`，点击“运行”检查自己的输入，点击“提交判题”检查固定用例。自由运行支持 `input()` 和 `print()`。内嵌的 MicroPython 支持基础语法、列表和 `math`，不带 NumPy 或 PyTorch。只运行自己信任的代码，不要粘贴凭据。
2. **完整模块**在随书的 `pytorch-labs.zip` 中。48 份空白接口和 5 个联调项目都可以用 CPU 练习。从 [labs/README.md](labs/README.md) 开始。完成一节后可以把自测记录导入网页。网页题通过、模块自测通过和独立完成分别计数。
3. **真实项目**提供数据生成方法、训练脚本、逐题记录和复核程序。阅读和复核使用随包数据，无需重新训练。算术实验的结果只适用于这一模型和配方，不能当作算法排名。

**从网页小题走到完整模块。** 在已有 Python 3.10 及以上环境中，解压练习包，进入含有 `pyproject.toml` 的根目录。已有兼容 PyTorch 时可直接执行后两行。第一行按项目配置安装依赖，`-e` 会让本地改动直接生效。第二行先核查参考实现，第三行再检查自己写的 [LoRA 模块](labs/unit/lora.py)。空白接口尚未实现时，第三行会报告失败。

```bash
python -m pip install -e .
python -m labs.check lora --answers
python -m labs.check lora
```

进度和草稿保存在当前浏览器。在线网页和本地文件各自保存记录。本地文件换路径、浏览器切换、无痕窗口关闭或清理网站数据都有可能使原记录不可用。请在“学习进度”里先导出备份，再移动或更新文件。导入备份会覆盖现有草稿。

## 从源码构建

源码包包含构建所需的教材和配套程序。先检查本机环境，本版使用 Node.js 24 和 pnpm 11.25.0 验证。第一次安装按锁文件获取依赖，以后可以复用本地依赖缓存。

```bash
node --version
pnpm --version
pnpm install --frozen-lockfile
pnpm run build
pnpm test
```

`--frozen-lockfile` 防止安装时改写依赖版本。`build` 从同一份 Markdown、LaTeX 和代码生成离线文件、静态站点及练习包。`test` 检查引用、公式、章节链接、实验记录和判题用例。日常预览用 `pnpm dev`，修改引用后用 `pnpm run sources` 更新索引。

| 交付物 | 用法 |
|---|---|
| `dist/深度学习与大模型后训练.html` | 双击打开，可单独复制。搜索 `4.1` 或 `6.2` 可直达样章 |
| `dist/pytorch-labs.zip` | 和网页内的下载内容相同。解压到新目录，保留自己的旧练习 |
| `dist/site/` | 交给静态服务器使用。`pnpm run preview` 预览。如放在子目录，构建前将 `HANDBOOK_BASE` 设为对应路径，例如 `/book/` |
| `dist/handbook-markdown.zip` | 另运行 `pnpm run export:markdown`，借助 WebKit 把图示、答案、导航和练习一并导出 |
| `dist/dl-posttraining-handbook-source.zip` | 另运行 `python3 -B scripts/source.py --verify`，用本地依赖缓存从压缩包重新构建并比较文件 |

如需一起保存，在生成上述文件后运行 `python3 -B scripts/delivery.py`。它将检查源码与练习包、整理静态站点，并生成 `dist/handbook-complete.zip`。完整包解压后直接双击其中的 HTML 即可。

[自动检查与发布](https://github.com/iur33/dl-posttraining-handbook/actions/workflows/checks.yml)使用 `HANDBOOK_BASE=/dl-posttraining-handbook/` 构建，验证项目子路径上的 51 个入口。主分支检查通过后部署到 GitHub Pages。拉取请求只做检查。可在本地用同样的路径构建后执行 `pnpm run test:site`。完整流程见[验证环境与命令](VERIFICATION.md)。

仓库里的章节源文件由构建程序插入图和代码。每节开头均有互动版入口。如果使用支持数学排版的 Markdown 阅读器，可以解压图文包，打开 `handbook/README.md`。发布页的 `SHA256SUMS-release.txt` 记录六个下载文件的校验值，用来核对本地文件是否完整。

## 审阅状态

[资料借鉴与章节对应](SOURCES.md) · [勘误](ERRATA.md) · [贡献说明](CONTRIBUTING.md) · [第三方来源及许可状态](THIRD_PARTY_NOTICES.md)

本稿使用 AI 辅助写作和编程。自动测试的覆盖范围已列出，尚待独立读者试做和专业审校。欢迎在[试读反馈与勘误](https://github.com/iur33/dl-posttraining-handbook/issues/new?template=reading.yml)留下具体卡住的一步、输入和预期结果。公开反馈前请移除账号、路径和个人草稿。

© 2026 iur33。原创代码使用 [MIT](LICENSE)，原创图文使用 [CC BY-SA 4.0](LICENSE-DOCS)。[署名与许可范围](COPYING.md)。

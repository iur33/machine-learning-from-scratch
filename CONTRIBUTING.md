# 参与编写与复核

最有帮助的反馈是一个能重复算出差异的最小例子。章节号、出错的输入、你预期的结果、实际结果、复现步骤各写一行即可。在互动版的公式右侧可以展开 TeX。在 GitHub 上点文件顶部的 Code 可查看原文。浏览器问题请说明打开方式、窗口宽度、字号和浏览器版本。请遮住个人信息，不上传学习记录、学校课件、真实对话、训练环境信息或凭据。

## 一节课怎样从初稿走到可用

1. 从一个具体问题入手。先说明为什么需要这个运算，再列符号、形状和约定。概率分布要写清随机变量、条件以及在哪一维求和。求导前说清求的是标量对哪个变量的偏导。
2. 例子要能用纸笔完整走通。矩阵宜用非方阵，分类题至少给一个不对称的分布。对照公式和 PyTorch 时指出哪一行做了转置，哪一维取了平均。若用了教学简化，说明恢复到真实模型时还缺哪一步。
3. 给一段形状正确、结果错误的反例。解释为什么常规输入不能区分两种写法，再写测试。例如注意力权重沿错误的轴归一化时，只有一个词的位置看不出问题。
4. 题目要练到正文出现过的能力。先列输入约定、输出形状、小样例和判定标准。提示、完整参考解、学生接口分开。每题至少三组固定用例。固定答案应有独立依据。
5. 来源优先选可定位的原论文段落、教材小节与框架文档，写明借鉴了公式、实验设计还是接口约定。不同版本有差异时写出适用条件。不要随稿复制无分发依据的图文。
6. 修改实验结论时附生成程序、数据划分、随机种子、精度设置、各阶段起点、样本量、原始输出和判分方法。观察与解释分开写，保留失败的分支。开发集诊断、最终测试与资源检查分开报告。

## 维护路径

| 改动 | 文件 | 检查 |
|---|---|---|
| 章节与导航 | `src/catalog.js`、`docs/guide/`、`docs/chapters/` | 章节短名应保持稳定，书签与进度依赖它们。运行 `pnpm run sources` 同步出处 |
| 推导、图示、问答 | `src/components/`、`docs/checks/` | 公式严格编译，切换数值后检查形状、坐标与说明。测试按钮的每个选项 |
| 网页练习 | `src/exercises.js`、`src/tasks/`、`src/components/Workspace.vue` | 核对题面、函数参数、边界输入、空实现、正确实现及错误实现 |
| 手写模块 | `labs/unit/`、`labs/mini_projects/`、`labs/solutions/` | 用框架函数、有限差分或独立实现做对照，加入会被拦下的真实错法 |
| 实验 | `projects/`、`src/experiment.js` | 先从逐题记录复核，再更新图表。只把已审查的练习和项目文件加入 `scripts/bundle.json` |

## 在一份稿子上维护三种读法

读者从[全书目录](README.md#contents)点进来的 Markdown 文件就是正文。请直接改 `docs/chapters/` 或 `docs/guide/` 中的段落。构建程序从同一份稿子生成互动网页和单文件 HTML，保留原来的章节标识、跳转和学习进度。

- 标题前单独放一行 `<a name="forward"></a>`，空一行再写 `## 从输入算起`。章内、跨章跳转均指向已有的具名位置。指向其他节时写相对文件路径，例如 `[矩阵的秩](lora.md#rank)`。另见 [GitHub 相对链接说明](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#relative-links)。
- 按 [GitHub 数学表达式说明](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)书写 LaTeX。行内写 `` $`x_i^2`$ ``，独立公式使用标为 `math` 的围栏代码块。含对齐符的多行算式放进独立公式。同步工具会保护行内比较符和矩阵换行符，避免 Markdown 提前解释它们。
- `<!-- book:… -->` 到 `<!-- /book -->` 之间是自动生成的内容。页首、页尾取自目录，代码来自 `labs/solutions/`，自检来自 `docs/checks/`，网页题来自 `src/tasks/`。改来源后运行 `pnpm run book:sync`，不要直接修改生成区。插入新的引用时，可单独写一行 `<!-- code:lora -->` 或 `<!-- widget:questions -->`，再运行同一条命令。
- 要让一小段 Python 在正文里直接运行，先用“自由运行”核对输入和输出。代码应独立可跑，读者能用 `print()` 看到结果。在 Python 围栏的上一行单独写 `<!-- run-python -->`。若要预填一行标准输入，例如 `3 7`，写 `<!-- run-python:3 7 -->`。每个小标题（`##`）下最多标一段普通 Python 和一段 PyTorch，方便从 GitHub 直接定位。运行 `pnpm run book:sync` 会在标记下生成链接。依赖外部数据或上文变量的片段保留普通代码块。
- 在 `scripts/expected.json` 中维护预期输出。正文示例按章节、段落和代码框顺序定位，例如 `axes/broadcast/2` 是广播段的第二段代码。参考模块按文件名定位。能确定输出的给出原样文本，随环境变化的标明格式，只有定义的说明调用后返回什么。运行 `pnpm run book:sync` 同步 GitHub 正文。不要把输出写进可复制的程序。
- 能独立运行并直接打印结果的 PyTorch 例子使用 `<!-- run-torch -->`。在 `scripts/torch-notebooks.mjs` 中加上对应章节和说明，运行 `node scripts/torch-notebooks.mjs --write` 从正文生成不含输出的笔记本。保持代码单元的编号不变，Colab 链接才能定位到对应示例。`pnpm test` 会检查是否同步。
- 图片使用页面初始状态。图注在 `scripts/figure-notes.json`，应指明输入、读图方法和能验证的结论。用同一组数核对正文、图示和图注。只修文字时无需重拍插图。

`pnpm run test:github` 只读检查 GitHub 版的目录、站内链接、数学排版、图文、代码和答案。它不需要 GitHub 账号。若要修改互动版，请在源码上操作，`.generated/`、`docs/.generated/` 和 `dist/` 会在构建时重建。

## 快速调图

先按下文装好项目依赖。调图用 WebKit 在后台打开页面并截图。若本机还没有配套浏览器，运行 `pnpm exec playwright-core install webkit`，只安装这一个浏览器引擎即可。

以 4.1 节的第 2 张图为例。在仓库根目录运行 `pnpm figure 4.1-2 --watch`，打开终端给出的本机地址。保存 Vue 组件或 CSS 样式后，页面会自动刷新。左右两栏分别显示桌面版和手机版，点“原图”可以和替换前的图片对照。编辑图注时会复用刚拍好的图片。按 Ctrl+C 停止预览。

| 目的 | 命令 |
|---|---|
| 查图号和标题 | `pnpm figure --list` |
| 只看一张图 | `pnpm figure 4.1-2` |
| 看 1.1 全节和另一张图 | `pnpm figure 1.1 softmax-1` |
| 只替换选中的宽、窄两张 PNG | `pnpm figure 4.1-2 --write` |

不加 `--write` 时，图片和可双击的 `index.html` 保存在 `dist/figure-preview/`，正式图片保持原样。第一次运行会准备本地数据。调图命令直接读取组件，使用独立的浏览器环境，无需重建整本书，也不会提交到 GitHub。

确认后用 `--write` 写入 `docs/images/figures/` 和 `docs/images/compact/`。如果还改了图注，运行 `pnpm run book:sync` 同步到章节。若改动影响全书，例如调整所有图的配色，运行 `pnpm run build` 后用 `pnpm run book:figures` 更新全部插图。提交前检查实际变更范围，按下文完成验证。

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
| `dist/从零学机器学习.html` | 双击打开，可单独复制。搜索 `4.1` 或 `6.2` 可直达样章 |
| `dist/pytorch-labs.zip` | 和网页内的下载内容相同。解压到新目录，保留自己的旧练习 |
| `dist/site/` | 交给静态服务器使用。`pnpm run preview` 预览。如放在子目录，构建前将 `HANDBOOK_BASE` 设为对应路径，例如 `/book/` |
| `dist/handbook-markdown.zip` | 另运行 `pnpm run export:markdown`，借助 WebKit 把图示、答案、导航和练习一并导出 |
| `dist/machine-learning-from-scratch-source.zip` | 另运行 `python3 -B scripts/source.py --verify`，用本地依赖缓存从压缩包重新构建并比较文件 |

如需一起保存，在生成上述文件后运行 `python3 -B scripts/delivery.py`。它将检查源码与练习包、整理静态站点，并生成 `dist/handbook-complete.zip`。完整包解压后直接双击其中的 HTML 即可。

[自动检查与发布](https://github.com/iur33/machine-learning-from-scratch/actions/workflows/checks.yml)使用 `HANDBOOK_BASE=/machine-learning-from-scratch/` 构建，验证项目子路径上的 51 个入口。主分支检查通过后部署到 GitHub Pages。拉取请求只做检查。可在本地用同样的路径构建后执行 `pnpm run test:site`。完整流程见[验证环境与命令](VERIFICATION.md)。

## 提交审阅前

按[验证说明](VERIFICATION.md)选取与改动相关的检查。提交说明列出验证过的环境和仍未覆盖的情况。遇到包含公式、交互与代码的跨页修改，最后还要从头走一次搜索、阅读、打开练习、失败、改正、导出和恢复的流程。

审阅稿、测试程序通过、独立同行复核和学习者亲自试做分开记录。没有读者反馈的章节保持审阅稿状态。提交前请核对第三方材料的授权。原创代码和图文分别遵循[本项目的两份许可](COPYING.md)。

<a name="mac-pytorch"></a>

## 在 Mac 上运行 PyTorch

本机版使用 macOS 自带的 WebKit 显示离线手册，在独立进程里执行选定的 Python。需要 macOS 13 或更高版本、Xcode 命令行工具和一个能导入 PyTorch 的 Python 环境。先按上面的构建说明准备前端依赖。在仓库根目录用这个 Python 环境运行下面的命令。

```bash
pnpm run build
python -I -B scripts/mac/build.py --check
python -I -B scripts/mac/build.py
```

第一行生成离线手册和练习包。第二行在不显示窗口的临时应用里核对广播、矩阵乘法、Softmax 梯度和自由输入。它会执行本仓库的测试代码，请先审阅来源。`-I` 让 Python 忽略用户级包和环境变量里的额外搜索路径，`-B` 关闭字节码文件写入。最后一行在个人应用程序目录 `~/Applications` 构建“从零学机器学习 · PyTorch.app”，同名旧构建会被替换。应用记录这个解释器的位置，换环境后需重新构建。应用只供本机使用，请勿把它上传到仓库。

首次打开定位到 1.1 的广播例子。点“运行 PyTorch”执行原例，点“编辑”可以改代码。每次打开应用后，首次执行本机代码需确认。这里只加载应用自带的手册，外部网页用浏览器打开。运行器没有网络监听端口。每次执行单独启动 Python，使用临时工作目录，最多 30 秒，输出上限为 64 KiB。**Python 仍拥有当前用户的文件和网络权限。** 只执行自己理解且信任的代码。普通示例与在线判题继续用 MicroPython。

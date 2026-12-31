# v0.9.0-rc 验证记录

检查日期为 2026 年 12 月 31 日。这份记录说明发布前的脚本和浏览器检查。每次提交的结果见 [GitHub Actions](https://github.com/iur33/dl-posttraining-handbook/actions/workflows/checks.yml)。本书使用 AI 辅助写作和编程，尚待独立同行审校和读者盲测。

## 如何先查一条自己拿不准的结论

选 [6.2 LoRA](docs/chapters/lora.md)。先确认基座的参数冻结，输入的梯度路径仍保留。用书中的输入、两块低秩矩阵和给定的输出梯度，在纸上写出本次反传的结果。

在解压后的练习包根目录执行下面两行。第一行只比较例题的导数，第二行检查自己写的模块。手写前想先验证环境，可以在第二行末尾加 `--answers`。

```bash
python -m labs.gradients lora
python -m labs.check lora
```

第一轮 A 的三个梯度都是零，B 的两个梯度分别为 6、12。取学习率 1/12，令 B 按普通梯度下降更新一次。第二轮应得到 A 的三个梯度 −10、−5、−5。这里固定了输出端传回的梯度，不能直接拿第二步数字去比较另一种损失。

[梯度检查程序](labs/gradients.py)把例题手算值、随书 PyTorch 实现的自动求导结果和另一份标量前向的中心差分放在一起。差分每次只改一个坐标，用两侧输出之差估计斜率。步长取十万分之一。两套环境中 33 个坐标的最大绝对差均约为 10⁻¹⁰。

| 节次 | 被核对的量 | 坐标数 |
|---|---|---:|
| 1.3 | 三分类交叉熵对原始分数的梯度 | 3 |
| 4.1 | 第二行第一个输出对 Q、K、V 投影权重的梯度 | 8 |
| 6.2 | 初始时和第一次更新后，A、B 的损失梯度 | 10 |
| 7.4 | 两动作期望奖励对两个分数的梯度 | 2 |
| 8.1 | 四种优势与概率比组合，裁剪收益对概率比的斜率 | 4 |
| 8.3 | 偏好损失对两条回答整句对数概率的梯度 | 2 |
| 8.4 | 固定样本、两种有效长度和一个填充位上的梯度 | 4 |

差分点避开不可导的拐点。抽样损失的检查固定了样本、旧参数和参照项。单点检查只能检验对应的数值关系，对公式的一般性还要结合每节所写的前提与推导。

## 已检查的覆盖面

| 范围 | 结果与边界 |
|---|---|
| 课程 | 9 章 48 节及 3 个指南页。每节检查前置导航、公式、图、代码、三道自检、网页任务、模块接口和参考来源 |
| 公式 | 394 组块公式、2684 处行内公式使用 KaTeX 严格编译。独立公式可查看 TeX。排版通过不能证明数学结论正确 |
| 桌面和窄屏 | WebKit 与 Chrome 各检查 510 组页面和窗口配置。全书常规字号覆盖 320、390、768、921、1120、1248、1440 像素，120% 字号另测 320、390、1248 像素。未发现整页横向溢出或独立公式被截断。宽表与代码支持区域内滚动。长命令默认折行，手动切换换行后核对底层文本不变 |
| Safari 27.3.1 | 后台打开与交付文件字节相同的本地副本。另用临时测试副本接入探针，隔离进度，遍历 51 页，检查搜索、因果图、公式源码、两节样章判题、中文输入输出、停止和草稿。系统网络保持原状，页面无 HTTP 资源请求 |
| 离线交互 | 在独立的断网浏览器配置里检查搜索、字号、主题、跳转、备份恢复、错误备份、自由运行、中止、进度导入和练习包下载。另对 3 个入口页、两种字号和 2 个编辑器检查 28 个宽度 |
| 交互图与概念题 | 59 张图、638 次控件操作、144 道自检的每个选项及对应反馈。另比对第 9 章曲线、筛选记录和导出数据 |
| 网页编辑器 | 50 题共 196 组固定用例。在 MicroPython 中验证参考解通过、空接口无法通过。浏览器逐题提交正确解，再检查错误参数和一份合法自定义输入。核对参数顺序、离散结果精确匹配和浮点容差 |
| 静态网页版 | 用本机临时服务分别挂载在根路径和 GitHub Pages 的项目子路径。分别在启用和关闭 JavaScript 时逐一打开 51 个 HTML 入口，核对正文和公式。另测带片段的链接、返回、无效章节回退和编辑器 |
| Python | 48 个模块、5 个联调项目，共 56 项测试。65 个故意引入的错误都被测试拦下。用练习压缩包的临时副本试走读者流程，确认空模块失败，答案移出导入路径后，正确实现仍通过 56 项，记录合并、去重正常 |
| 来源 | 检查章节中的 127 条内部链接和 139 个公开引用地址。去掉页码等片段后有 136 个不同的外部地址。对限制脚本请求的《动手学深度学习》页面另行核对。PyTorch 文档使用 stable 入口，核验日期见[来源索引](SOURCES.md)。页面会随版本变化 |
| 安装 | 从练习 ZIP 建立临时环境，检查 wheel 普通安装包中的 117 个 Python 模块、依赖声明与 MIT 许可，并验证可编辑安装的实际导入位置 |
| 构建 | 解压源码到新目录，用锁文件和本地依赖缓存重新构建，比较离线 HTML 和练习 ZIP 的全部字节。无需原有学习目录。Markdown 阅读包独立核对文件路径及章节锚点 |

### 环境与复查命令

前端使用 Node.js 24.24.0、pnpm 11.25.0、Playwright Core 1.66.0，浏览器另测 Chrome 159 及系统 WebKit。先按 [README](README.md) 安装依赖并构建。机器上还没有与测试工具匹配的 WebKit 时，`pnpm exec playwright-core install webkit` 会下载对应引擎。按顺序运行可以减少同时占用的内存。

```bash
pnpm test
pnpm run test:atlas
pnpm run test:browser
pnpm run test:figures
pnpm run test:site
pnpm run export:markdown
python3 -B scripts/source.py --verify
```

`atlas` 逐页量宽度和公式边界。`browser` 检查学习与判题流程。`figures` 操作图和题。`site` 临时启动静态站点并在完成后关闭。前四项浏览器检查可设置环境变量 `BOOK_BROWSER=chrome` 改用本机 Chrome。`export:markdown` 使用 WebKit。`--verify` 需要本地已经缓存锁文件里的依赖。`-B` 避免生成 Python 缓存文件。

若要在 macOS 上用系统 WebKit 复查，可以把随书小程序编译到临时目录。第一行需要已有的 Swift 工具链。第二行在临时 WebKit 视图中打开本地文件，三个数字是要测试的窗口宽度。这个程序不打开 Safari，也不读取常用浏览器资料。

```bash
swiftc checks/renderer.swift -o "$TMPDIR/handbook-renderer"
"$TMPDIR/handbook-renderer" dist/深度学习与大模型后训练.html checks/webkit.js 390 1280 1248
```

Python 练习在两套 CPU 环境检查，分别为 Python 3.10.21 配 PyTorch 2.5.1 及 Python 3.11.18 配 PyTorch 2.14.1。下列检查不需要 GPU。最后一项需在已经构建的源码根目录执行，临时记录会随测试目录一起清除。

```bash
python -m labs.check all --answers
python -m labs.mutations.test_mutations
python -m labs.gradients all
python -B checks/student.py
```

在含有 pip、setuptools 77.0.3 或更高版本以及 wheel 的 Python 3.10 及以上环境里，运行 `python -B checks/distribution.py` 可离线核对练习包的打包和可编辑安装。程序会解压到临时目录，不改动自己的答案。

如需要重新核查公开链接，在可以联网的环境运行 `python3 -B checks/links.py`。它只检查服务器响应。核对具体论断请在[逐节索引](SOURCES.md)定位原文和使用范围。

## 实验结论的适用范围

[分组表格项目](projects/grouped-table/README.md)与[多层感知机项目](projects/toy-mlp/README.md)各有数据和统计检查程序。[算术实验](projects/tiny-reasoner/README.md)包含三次独立初始化、每个种子的六个主分支、验证集补充诊断和一次容量检查。六个分支在同一批 600 题上测试，共 10,800 条预测。三个种子复用了题目，不能当成 10,800 道独立题。下列命令使用随包数据，默认不训练模型。

```bash
python -B projects/grouped-table/audit.py
python -B projects/toy-mlp/audit.py
python -B projects/tiny-reasoner/audit.py
python -B checks/notebook.py
```

主实验为 10,635,648 参数的自建字符模型与自建加法数据，运行在一张 H100 PCIe 上。约 5 亿参数的版本只检查了每个分支的两次更新，并限制了框架分配器额度。没有得到这个版本的准确率，也没有在 16 GiB 实体显卡上验证。约 15 亿参数的配置只有预算估计。Notebook 默认的离线复核流程已执行，未在 Colab 云端运行。三组训练的平均数不代表其他任务、规模和算力下的算法优劣。

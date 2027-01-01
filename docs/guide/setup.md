# 运行环境与练习包

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[从第一节开始](../chapters/axes.md)　·　[打开互动版](https://iur33.github.io/machine-learning-from-scratch/#setup)　·　[练习包说明](../../labs/README.md)

<details>
<summary>本页目录</summary>

- [01　浏览器能做什么](#browser)
- [02　输入、输出和判题](#judge)
- [03　怎样开始 PyTorch 手写](#torch)
- [04　不看答案，怎样检查一个导数](#gradients)
- [05　怎样记录通过的模块](#record)
- [06　三个无需训练的结果检查](#audit)

</details>
<!-- /book -->

阅读、改图、用 Python 试算和提交网页题，都能在一个 HTML 里完成。想检查真正的张量、梯度和模型参数，再下载配套练习包。两种练习用同一个例子时，先用网页弄清一行数，再写批量实现。

<a name="browser"></a>

## 浏览器能做什么

双击 HTML 和用浏览器打开网站都运行 MicroPython。即使电脑已安装 PyTorch，也要在终端或接入本机 Python 的专用阅读器里调用它。

从 GitHub 下载离线压缩包后，解压并双击 `从零学机器学习.html`。在线版页尾的“下载离线 HTML”可以直接保存这个文件。更换文件位置或浏览器前，请先在“学习进度”中导出备份。

单文件版把字体、排版后的公式、编辑器、Python 解释器和练习压缩包放在一起。无需启动服务，断网后仍可刷新。若系统默认把 HTML 当文本打开，请用新版 Safari、Chrome 或 Edge 打开该文件。浏览器需要支持 JavaScript、WebAssembly 和后台工作线程，后两者用来运行 Python 和中止死循环。

浏览器版的普通示例和判题使用 MicroPython，适合本书用到的数值、函数、列表与 `math`。部分标准库、错误提示和浮点细节与桌面 Python 有差异。它没有内置 NumPy、PyTorch，也不提供安装第三方包的功能。练习环境只供你运行自己理解的代码，避免粘贴账号、密钥或陌生脚本。

### 怎样运行带有 import torch 的代码

看到“运行 PyTorch”时，点击它，输出会显示在当前代码框下方。Mac 本机版调用构建手册时选定的 Python 环境。你也可以在任意一节的“手写练习 → 自由运行”里写 `import torch` 和 `print(torch.__version__)`，查看实际用到的版本。每次运行都会从头执行。想看函数的结果，要在同一代码框末尾调用它并打印返回值。

在网页和离线 HTML 里，无法直接运行的示例会在代码下方给出**预期输出**。例如[两套房共用偏置](../chapters/axes.md#broadcast)时，第一行是甲房，右上角的 1 是月租调整量。只定义函数的代码不会打印结果，框下会说明调用时返回什么。

如果想改动 PyTorch 示例，也可以打开 [1.1 广播与矩阵乘法](https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/axes.ipynb)或 [1.3 Softmax 与梯度](https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/softmax.ipynb)。这是两份可在线编辑的笔记本，选中代码后按 `Shift + Enter` 运行。

Mac 本机版每次打开后首次运行本机代码时会请求确认。代码能访问本机文件和网络，只运行自己信任的内容。每次最多运行 30 秒，最多输出 64 KiB。普通 Python 示例和判题仍在浏览器内运行。网页、离线 HTML 和 Mac 应用分别保存进度，切换前可以从“学习进度”导出备份。

<a name="judge"></a>

## 输入、输出和判题

选择 [单样本交叉熵](../chapters/softmax.md#exercises)。每道题保留一个名为 `solve` 的函数。自定义输入最外层是参数数组，因此 `[[0,0,0],1]` 对应调用 `solve([0,0,0],1)`。输入用 JSON 语法，布尔值为 `true` 或 `false`，Python 代码里写 `True` 和 `False`。

1. 先算当前输入。三个分数相等，正确类别概率是 $`1/3`$，所以预期损失为 $`\log3\approx1.098612`$。把结果写在 `return` 后面。`print` 只用来观察中间值。
2. 点“运行”或在编辑器里按 `⌘ Enter`、`Ctrl Enter`。自定义样例的预期值由参考函数计算。“提交判题”会另外执行整组预先准备的用例，检查形状和每个数值。计数、掩码、词元编号与字节数等离散结果要完全一致。浮点结果允许绝对差不超过 $`10^{-6}(1+|y_{\rm expected}|)`$。
3. 如果失败，先看第一处不匹配的坐标。返回了错误形状就先改维度，数值偏一点再查归一化、精度与运算顺序。题目提示和参考实现可以单独展开。试跑参考代码不会覆盖草稿或记录个人通过。
4. “自由运行”支持 `input()` 与 `print()`。`input()` 每次读取一行，`print()` 把结果显示出来。

三个类别平分概率，正确类占 $`1/3`$。交叉熵在这里就是取负自然对数，$`-\ln(1/3)=\ln3`$。先核对这个数，再试不相等的分数。

读 `map(int, input().split())` 要从里面开始。输入 `3 7`，先按空白拆成两个字符串，再分别转成整数，最后按顺序交给左边两个变量。

### 直接在书里运行

在互动版或离线版里，点下方代码框的“运行”。它会读取输入框里的 `3 7`，输出 `10`。把输入改成 `4 8` 再试一次。点“编辑”可以修改代码，按 `⌘ Enter` 或 `Ctrl Enter` 重新运行。长循环可以点“停止”，超过 8 秒也会自动停止。

<!-- run-python:3 7 -->
[在互动版运行本例](https://iur33.github.io/machine-learning-from-scratch/#setup/judge/example)

```python
a, b = map(int, input().split())
print(a + b)
```

<!-- book:result -->
**预期输出**

```text
10
```

标准输入为 3 7。
<!-- /book -->

每次运行都从头执行本框的代码。改动只在当前阅读页保留，点“恢复原例”可以重来。需要保留草稿时，请用“手写练习”里的“自由运行”。示例运行不会计入判题进度。

<a name="torch"></a>

## 怎样开始 PyTorch 手写

下载并解压 `pytorch-labs.zip`。在已经有 Python 和 PyTorch 的环境中，打开包含 `labs/` 与 `projects/` 两个子目录的文件夹。若要从命令行开始，先在这个文件夹打开终端。下面第一行检查解释器和库版本，第二行只验证参考实现。已有兼容环境就不需要再装一份。

```bash
python -c "import sys, torch; print(sys.version, torch.__version__)"
python -m labs.check all --answers
```

<!-- book:result -->
**预期输出 · 通过时**

```text
检查参考答案
…
OK
```

第一条命令打印本机 Python 和 PyTorch 的版本。上面节选第二条命令的输出，省略了逐项检查和用时。
<!-- /book -->

练习已在 Python 3.10.21 配 PyTorch 2.5.1 和 Python 3.11.18 配 PyTorch 2.14.1 上检查。单节和联调只需 CPU。若缺少 PyTorch，请根据实际环境查看 [官方安装选择器](https://pytorch.org/get-started/locally/)。完整的训练项目单独说明硬件要求。没有 GPU 也可以阅读所有结果、检查训练记录与逐条判分。

如果环境还缺依赖，可在独立的 Python 环境里运行 `python -m pip install -e .`。点号选择当前目录，`-e` 让练习文件的修改直接生效。重做第一章的分组表格项目时，把点号换成 `".[table]"`，会同时安装 NumPy 和 scikit-learn。已满足需求时可以跳过安装。

已有兼容环境可跳过。macOS 在项目根目录用 `python3 -m venv .venv` 建立独立环境，再用 `source .venv/bin/activate` 在当前终端启用它。zsh 下请保留 `".[table]"` 的引号，避免方括号被解析成文件匹配模式。

<!-- book:widget:actions -->
参见[配套练习说明](../../labs/README.md)。
<!-- /book -->

从 1.1 的 `labs/unit/axes.py` 开始，依次补全 `affine`、`backward` 和 `standardize`，分别完成线性层前向、手算梯度和按列标准化。`python -m` 表示从当前目录加载指定模块，`labs.check` 是随书的检查程序。去掉 `--answers` 后，它会检查你的实现。

```bash
python -m labs.check axes
```

<!-- book:result -->
**预期输出 · 通过时**

```text
检查手写代码
…
OK
```

还没补全练习时会看到 NotImplementedError。按提示补全函数再运行，最后一行出现 OK 才表示通过。
<!-- /book -->

如果看到 `NotImplementedError`，按提示找还没补完的函数。通过后再按节号做 1.2 的 `prob.py` 和 1.3 的 `softmax.py`。检查时把命令末尾的 `axes` 换成对应文件名，省略 `.py`。其他章节的短名字都印在练习区。更新练习包时请另存自己的实现，避免解压覆盖。

<a name="gradients"></a>

## 不看答案，怎样检查一个导数

先用 $`f(w)=w^2`$ 试算，$`[f(1+h)-f(1-h)]/(2h)=4h/(2h)=2`$。再看注意力例子，$`f(w)=2/(1+3^w)`$，分母求导得 $`3^w\ln3`$，所以 $`f'(1)=-2\cdot3\ln3/4^2`$。

假设横轴是要检查的一项参数 $`w`$，纵轴是损失 $`L`$。固定其他参数，把 $`w`$ 向左和向右各移动一点，两端连线的斜率就能近似当前的导数。这个方法叫**中心差分**。它只需要前向计算，适合检查自己推出来的负号和系数。

```math
L'(w)\approx\frac{L(w+h)-L(w-h)}{2h}
```

以 [4.1 的第二行输出](../chapters/attention.md) 为例，拿第二个查询的唯一分量作 $`w`$。它原来等于 1，两个键分别为 $`0`$ 和 $`\ln 3`$。输出第一项等于 $`2/(1+3^w)`$。先自己求导，在 $`w=1`$ 处应得到 $`-0.375\ln 3\approx-0.412`$。再在练习包根目录运行下列命令。

```bash
python -m labs.gradients attention
python -m labs.gradients all --step 1e-5
```

<!-- book:result -->
**预期输出 · 格式示意**

```text
通过 8 个坐标，最大绝对误差 …
通过 33 个坐标，最大绝对误差 …
```

上面是两条命令各自的末行。省略号处是实测误差。每个坐标的误差都要不超过 0.0000002。
<!-- /book -->

第一行只看该节，找到 `Q2`。第二行核对交叉熵、注意力、LoRA、策略梯度、PPO、DPO、GRPO 共 33 个坐标。每行依次给出手算值、PyTorch 自动求导、独立标量程序的中心差分和三者最大绝对误差。`--step` 是 $`h`$，默认十万分之一。过大时两点离目标太远，过小时浮点相减会丢失有效数字。

核对前先确定在对谁求导。在 PPO 中，对比值的导数和对数概率的导数相差一个比值。工具采用书中的比值轴，选取远离裁剪拐点的位置。GRPO 只检查固定样本上的损失，未对采样过程求导。程序读的是配套参考实现，不会给你记通过。自己的实现仍需单独运行 `labs.check`。

<a name="record"></a>

## 怎样记录通过的模块

下面一行只检查你的自注意力。成功后，`--record` 会在当前目录写出 `模块自测.json`。多次使用可以把不同章节的通过结果合到同一份文件。它只包含标识和章节短名，不包含代码、分数或个人信息。

```bash
python -m labs.check attention --record
```

<!-- book:result -->
**预期输出 · 首次通过时**

```text
已保存 1 节模块自测结果。可在手册的学习进度中导入。
```

首次只保存这一节时显示 1。已有自测记录时，数字是合并后通过的总节数。
<!-- /book -->

在右上角“学习进度”中点“导入模块自测”，选择这份 JSON。已经导入的章节会保留。模块自测记录供个人使用，没有防伪功能。`--answers` 不能生成这份记录，五个联调项目也不会计入 48 节的数字。

“导出备份”保存学习进度、自检、网页代码和输入草稿。Mac 应用和双击打开的离线 HTML 还会备份私人批注。网页导入时跳过批注，请保留本地版的原始备份。导入没有批注字段的旧版备份时，本地版已有批注会保留。更改文件名、换浏览器或清空缓存前先导出。部分浏览器限制本地文件持久化，出现提示时请在关闭标签前备份。练习包里的 Python 文件需要你自己保留，网页备份不包含这些文件。

<a name="audit"></a>

## 三个无需训练的结果检查

先会检查 1.1 就够了。下列项目检查涉及 1.5 的分组、2.6 的训练流程和第 9 章的实验记录，做完相应项目再回来核对。

在练习包根目录执行以下命令，只需 Python 标准库。第一条核对分组、填补与分类指标。第二条核对算术格式与判分反例。第三条检查第 9 章的训练曲线、逐题预测和统计表。它们读取已有记录，无需下载模型，也不会重新训练。

```bash
python projects/grouped-table/audit.py
python projects/toy-mlp/audit.py
python projects/tiny-reasoner/arithmetic.py
python projects/tiny-reasoner/audit.py
```

<!-- book:result -->
**预期输出 · 摘录**

```text
Verified: 160 disjoint groups, 5 folds, training medians, 640 predictions per model.
Epochs 43 / best 18 / minimum validation loss 0.4507456
Data OK: 5050 unique unordered pairs. Three counterexamples per task.
Checked 3 seeds, 18 held-out prediction sets and 12 development-only comparisons.
```

每条命令各摘一行，依次核对交叉验证、早停、算术题和评测记录。
<!-- /book -->

正式训练和小规模流程检查的命令分开放在 `projects/tiny-reasoner/README.md`。重新训练会使用计算资源，应在有权限且负载允许的环境中单独运行。先在 [项目协议](../chapters/design.md#protocol) 对照输入输出，再判断自己究竟需要复算指标、验证程序还是重做实验。

<!-- book:footer -->
---

[全书目录](../../README.md#contents)　·　[学习指南](index.md)　·　[符号与维度](notation.md)　·　[1.1 矩阵、转置与广播](../chapters/axes.md) →　·　[下载离线版](https://iur33.github.io/machine-learning-from-scratch/downloads/handbook-offline.zip)　·　[提交反馈](https://github.com/iur33/machine-learning-from-scratch/issues/new?template=reading.yml)
<!-- /book -->

# 来源与第三方声明

## 原创部分

© 2026 iur33。原创代码及书中代码片段按 [MIT](LICENSE) 发布。原创正文、练习文字和插图按 [CC BY-SA 4.0](LICENSE-DOCS) 发布。详见[适用范围和署名示例](COPYING.md)。第三方材料保留自身条款。

## 教学来源

各节末尾的“参考与阅读建议”和[逐节索引](SOURCES.md)列出借鉴的公式、算法、接口或验证方式。文献和课程提供概念与问题背景。教材使用自建例句、数值和示意图，不随包分发课堂幻灯片、习题、其他教材全文、模型权重或个人日志。读者可通过公开来源核对。正文、图示、参考实现与自动化检查由 AI 协助编写，测试只能证明所列输入上的行为。合成数据和训练日志的生成方式见[实验说明](projects/tiny-reasoner/README.md)。

## 随书组件

| 项目 | 用途 | 许可及核查位置 |
|---|---|---|
| [MicroPython](https://github.com/micropython/micropython) 的 WebAssembly 版，PyScript 变体 1.29.0-6 | 在浏览器本地运行小型程序，构建时把二进制嵌入工作线程 | 见 `vendor/python/LICENSE` 和该目录包描述 |
| [Vue](https://github.com/vuejs/core) | 阅读页与图示 | MIT |
| [KaTeX](https://github.com/KaTeX/KaTeX) | LaTeX 排版及字体 | MIT，另见上游发行包 |
| [CodeMirror 5](https://github.com/codemirror/codemirror5) | 离线 Python 编辑器 | MIT |
| [fflate](https://github.com/101arrowz/fflate) | 练习包的压缩和核对 | MIT |
| [highlight.js](https://github.com/highlightjs/highlight.js) | 代码着色 | BSD-3-Clause |
| [Markdown-it](https://github.com/markdown-it/markdown-it) | Markdown 解析 | MIT |
| [Vite](https://github.com/vitejs/vite)、[VitePress](https://github.com/vuejs/vitepress) | 构建和静态站点 | MIT，具体依赖见锁文件 |

离线单文件随附依赖许可，静态站点提供 `THIRD-PARTY.txt`。源仓库保留 MicroPython 原始文件。构建时将解释器改为读取内嵌二进制，使网页练习可在本地文件中运行。第三方项目的署名、许可和商标分别归原权利人。PyTorch、浏览器和 Python 开发环境由使用者独立准备。

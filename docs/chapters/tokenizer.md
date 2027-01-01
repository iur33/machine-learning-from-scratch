# 5.1　从字节对编码到对话模板

<!-- book:header -->
[全书目录](../../README.md#contents)　·　[第 5 章　语言模型与推理](../../README.md#chapter-5)　·　[代码](#code-tokenizer)　·　[手写练习](#exercises)　·　[互动版（可操作图示）](https://iur33.github.io/machine-learning-from-scratch/#tokenizer)　·　[网页判题](https://iur33.github.io/machine-learning-from-scratch/#tokenizer/ide)

建议先读　[1.2 概率、似然与 MAP](prob.md)

<details>
<summary>本节目录</summary>

- [01　第一层转换发生在神经网络之前](#units)
- [02　把一份小语料的合并规则学出来](#count)
- [03　计数时可以重叠，替换时不能](#overlap)
- [04　编码时只重放规则](#implementation)
- [05　一个汉字为什么可能拆成三个词元](#unicode)
- [06　词表越大越划算吗](#cost)
- [07　给一段对话加上可复查的边界](#chat)
- [08　给分词器写三类测试](#practice)
- [09　参考与阅读建议](#sources)

</details>
<!-- /book -->

给同一个模型两次输入“明天去北京”，只在其中一次前面加个空格，词元数量和编号都可能改变。模型究竟看到了什么？用两个短字符串训练一套小分词器，就能把原文、词元、编号和向量分开。

<a name="units"></a>

## 第一层转换发生在神经网络之前

词元（token）是模型一次接收或预测的离散单位。它可以是字、词的一部分、空格和单词的组合，也可以是控制对话边界的特殊符号。分词器（tokenizer）把文本变成编号序列，嵌入层才把编号变成可微的向量。

| 表示 | 一个可能的例子 | 形状或单位 |
|---|---|---|
| 文本 | `abab` | 4 个英文字母 |
| 分词 | `ab · ab` | 2 个词元 |
| 编号 | $`[256,256]`$ | 长度 2 的整数序列 |
| 嵌入输出 | $`[E_{256},E_{256}]`$ | $`2\times D`$ |

这张表提前展示了下一小节第一轮合并的结果，`ab` 用新编号 256 表示。$`D`$ 是每个词元的向量宽度。编号 256 比 98 大，不代表词元更重要、语义更强或更接近别的高编号词。训练产生的语义关系体现在矩阵 $`E`$ 的行向量中。

只收录完整单词会遇到生僻词、拼写变体和未见组合。拆成很小的单位，又会让序列变长。字节对编码（Byte Pair Encoding，BPE）在这两端之间作了一种具体取舍。保留小单位用来组成新片段，给常常相邻的组合单独分配编号。

空格也有编号，普通空格是 32。`"a b"` 比 `"ab"` 多一个字节，可能匹配完全不同的合并规则。

<a name="count"></a>

## 把一份小语料的合并规则学出来

用两个彼此独立的片段 `abab` 和 `aba`。教学版直接从 UTF-8 字节出发，字节编号是 0 到 255。英文字母 `a` 是 97，`b` 是 98。下面的小表用点隔开编号，点本身不属于片段。

| 片段 | 开始时的编号 | 贡献的相邻对 |
|---|---|---|
| `abab` | 97 · 98 · 97 · 98 | `ab` 两次，`ba` 一次 |
| `aba` | 97 · 98 · 97 | `ab` 一次，`ba` 一次 |

设第 $`s`$ 个片段里当前有 $`T_s`$ 个符号，$`x_{s,i}`$ 是位置 $`i`$ 的编号。对相邻对 $`(a,b)`$，它的频数是

```math
C(a,b)=\sum_s\sum_{i=0}^{T_s-2}
\mathbf 1[x_{s,i}=a,\ x_{s,i+1}=b].
```

上式按片段单独求和，所以前一段的尾字节和后一段的首字节不相邻。若用词频表压缩相同片段，每个片段贡献的计数还要乘出现次数。

`list("ab".encode("utf-8"))` 得 `[97,98]`。初始 256 个编号覆盖 0 到 255，所以第一个新编号可用 256。

第一轮 `ab` 为 3，`ba` 为 2。合并 `(97,98) → 256`，两行变成 `[256,256]` 和 `[256,97]`。第二轮这两种相邻对都只出现一次。为了让结果可复现，教学代码约定等频时按编号对的字典序选较小者，选中 `(256,97) → 257`，其内容是 `aba`。最后一轮把 `(256,256)` 记为 258，表示 `abab`。

先只读两个片段里相邻的字母。每个格子的大字是当前词元，小字是它的编号。切到第 1 轮后，原来相邻的 97 和 98 被装进同一格，获得新编号 256。先数还剩几格，再决定下一轮要合并哪一对。

<!-- book:widget:bpe -->
<picture>
  <source media="(max-width: 640px)" srcset="../images/compact/tokenizer-1.png">
  <img src="../images/figures/tokenizer-1.png" width="100%" alt="图 5.1-1　两个片段里的相邻词元对">
</picture>

**图 5.1-1　两个片段里的相邻词元对。** 起初 a 和 b 各占一格，字节编号分别是 97、98。上排贡献两个 ab，下排贡献一个 ab。合并这三对后，七格变成四格。两排之间不跨行计数。 [打开交互图](https://iur33.github.io/machine-learning-from-scratch/#tokenizer/count)
<!-- /book -->

第一轮一共减少 3 个位置，第二轮减少 1 个，第三轮又减少 1 个。从原来 7 个字节变成两个符号。这里我们特意让规则学到可以记住整个语料，真实分词器需要用未参与学习的文本检验压缩效果。

<a name="overlap"></a>

## 计数时可以重叠，替换时不能

把语料换成 `aaaaa`。从相邻位置看，`aa` 出现 4 次，分别从下标 0、1、2、3 开始。若已经把第 0 和第 1 项合成一个新符号，就不能再用第 1 项和第 2 项合并。

从左向右替换，结果是 `[256,256,97]`。这次从 5 项减少到 3 项，只减少两项。相邻对的出现次数和实际缩短的长度不同。若把训练规则写成“每次选出必然能使总长度减少最多的一对”，这一例就提醒你两种准则并不总等价。

再考虑 `abc`，已有规则先合并 `bc`，再合并 `ab`。第一步后只剩 `a · bc`，第二条规则已没有匹配对象。若从左开始永远找最长词，可能变成 `ab · c`。因此要保留合并的优先级。

试用规则先合 bc 再合 ab。输入 abc 时按优先级切成 a 与 bc。若只存词表并从左取最长，反而会先拿 ab，丢掉了训练顺序。

<a name="implementation"></a>

## 编码时只重放规则

训练时统计频数、挑选规则，得到固定的词表和合并顺序。使用模型时，新句子到来，沿用已经学到的规则。如果对每个新句都重新编号，模型就会用同一行嵌入表示不同的东西。

<!-- book:code:tokenizer -->
<a name="code-tokenizer"></a>

[查看源文件 `tokenizer.py`](../../labs/solutions/tokenizer.py)

```python
"""5.1 字节级 BPE 教具。词边界由调用方指定，不引入正则预切分。"""
from collections import Counter


def merge(seq, pair, code):
    """自左向右，不重叠地替换整数对，返回新列表。"""
    out, i = [], 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(code)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def learn(words, steps):
    """每个字符串单独作为一个片段，等频取编号对中字典序最小者。"""
    rows = [list(w.encode("utf-8")) for w in words]
    rules = []
    for code in range(256, 256+steps):
        counts = Counter((a,b) for row in rows for a,b in zip(row,row[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p:(-counts[p],p))
        rules.append(pair)
        rows = [merge(row, pair, code) for row in rows]
    return rules


def encode(text, rules):
    """单片段。按训练次序重放规则，不在新输入上学习新规则。"""
    ids = list(text.encode("utf-8"))
    for code,pair in enumerate(rules,256):
        ids = merge(ids,tuple(pair),code)
    return ids


def decode(ids, rules):
    """先拼接字节，最后一次性解码。"""
    vocab = [bytes([i]) for i in range(256)]
    for a,b in rules:
        vocab.append(vocab[a]+vocab[b])
    return b"".join(vocab[i] for i in ids).decode("utf-8")
```

**预期输出 · 仅定义，不打印**

只有一条规则把字节对 (97,98) 合为编号 256。encode 把 abab 编成 [256,256]，decode 能还原出 abab。
<!-- /book -->

`merge` 中的游标命中时前进两格，否则前进一格。`learn` 里的 `zip(row,row[1:])` 把第 $`i`$ 项和第 $`i+1`$ 项并排交给计数器。`min` 的比较键先放负计数，频数越高越靠前，再比较原始编号对。这条并列约定只属于当前实现。

外层 `for seq in corpus` 逐条取序列，内层 `for pair in zip(seq,seq[1:])` 逐对计数。`min` 先比较负次数，次数越大越靠前，平局再比较编号对。

`encode` 依次应用训练规则。因为新编号只可能从更早的编号合并而来，本例只需按序走一遍规则清单。工业实现会加速查找和更新受影响的相邻对，还会处理规范化、预切分和特殊词元。教学版主要给你一个可以逐行追踪的版本。

<a name="unicode"></a>

## 一个汉字为什么可能拆成三个词元

猫的 UTF-8 字节为 `[231,140,171]`。单独一个字节可能无法解码，先拼回整个字节串再解码。`bytes([97])` 给一个字节，`bytes(97)` 却给 97 个零。

字符串 `猫` 在 UTF-8 中由十六进制字节 `E7 8C AB` 组成，即十进制 $`[231,140,171]`$。若没有任何相关合并规则，就保留三个编号。换一套从字节起步的独立词表，若已学到 `(231,140)` 和 `(256,171)` 两条规则，在这套小词表里整个汉字只需一个新编号 257。

一个字节可能只是某个字符的中间部分，单独解码会失败。先把每个编号还原成字节片段，把所有片段拼好，再整体按 UTF-8 解码。你可以拿 `猫喜欢鱼`、换行、前导空格和表情做一次往返检查。

```math
{\mathrm{decode}}({\mathrm{encode}}(s))=s.
```

这条式子适用于本节没有不可逆规范化、保留所有字节、没有截断、也没有跳过特殊词的实现。若另一个分词器提前统一了大小写、空白或 Unicode 形式，应先明确要还原的是哪一个版本的输入。

<a name="cost"></a>

## 词表越大越划算吗

令词表大小为 $`V`$，向量宽度为 $`D`$。输入嵌入矩阵有 $`VD`$ 个参数。把词表增加 10,000 项，若 $`D=1024`$，只算输入表就增加 10,240,000 个参数。每个数占 2 字节时约为 19.53 MiB。若输出层与输入表不共享权重，还有一份同量级开销。

每个位置的 D 个隐藏值最终要变成 V 个词表分数，输出权重形状为 `[D,V]`。词表扩大可能缩短序列，也会增加这一步的计算量。

另一方面，假设一批相同文本的序列长度从 1000 变成 800。显式注意力分数表的元素比例是 $`(800/1000)^2=0.64`$。这是减少了 36% 的配对项，整机运行时间还受词表投影、缓存和实际内核影响。

分析分词器时，可以对同一份未参与学习的文本记录总字节数、词元数、长样本分位数和是否无损还原。若甲模型把同一句话分成 5 个词元，乙模型分成 20 个，下一节的每词元困惑度也无法直接当成同一单位比较。

<a name="chat"></a>

## 给一段对话加上可复查的边界

对话模板（chat template）决定系统说明、用户输入和助手输出怎样排列成模型实际接收的一串词。下面自定义一套可读符号，不能直接拿去替换某个现成模型的模板。

`transformers` 是加载模型和分词器的 Python 库。聊天模板把角色和正文排成模型熟悉的序列。先看渲染出的字符串，再看编号，避免重复插入开始符。

| 位置 | 连续内容 | 用在什么地方 |
|---|---|---|
| 开头 | `<BOS>` | 整条会话的起点 |
| 第一轮 | `<user>2+3?<end>` | 用户问题 |
| 回答前缀 | `<assistant>` | 提示现在轮到助手 |
| 训练时已有的示范 | `5<end>` | 指定希望模型生成的内容及停止位置 |

推理时，最后一行还不存在。监督微调时，最后一行包含目标，哪些位置产生损失要看具体训练约定。多轮对话必须检查每一个回合，尤其是结束符和下一轮角色标记的交界处。

用支持模板的分词器时，下面两种方式可以相互核对。`tokenizer` 代表已经与目标模型匹配的对象，`messages` 是一组带角色的消息。若配置不同，不要先假定两条路径等价。

```python
messages = [
    {"role": "user", "content": "2+3?"},
    {"role": "assistant", "content": "5"},
]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=False)
ids1 = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=False,
    return_dict=False)
ids2 = tokenizer(text, add_special_tokens=False)["input_ids"]
print(repr(text), ids1[:12], ids1[-12:])
assert ids1 == ids2
```

<!-- book:result -->
**预期输出 · 格式示意**

```text
'…2+3?…5…' […] […]
```

需要已配置对话模板的 tokenizer。程序会打印含“2+3?”和“5”的模板文本，以及开头和末尾各至多 12 个词元编号。下面只示意格式，实际文本和编号由分词器决定。两条路径得到的全部编号一致时，最后的断言会安静通过。
<!-- /book -->

`repr` 让多余的换行和空格显形。第二条路径已经从模板拿到控制符，所以再次分词时关闭自动加特殊符号。若模型的模板不支持某个角色，先按该模型的说明检查。不要只靠生成内容看上去正常就认定边界正确。

<a name="practice"></a>

## 给分词器写三类测试

第一类测规则。输入五个相同字节，检查能否保留最后一个。第二类测往返。输入含多字节字符和连续空格的文本，要求按原样还原。第三类测对话。逐个打印编号对应的词元，确认助手回答前后各出现几次起始符和结束符。

用两条语料 abab、aba 测三轮。先合 ab，得到 `[256,256]` 和 `[256,97]`，再依平局规则合 aba，最后合 abab。解码应逐字节还原。

<!-- book:widget:questions -->
### 合上笔记，试着回答

**1. aaaaa 里相邻的 aa 有四个。从左向右一次合并后剩几个符号？**

- A. 1
- B. 2
- C. 3

<details>
<summary>核对答案与理由</summary>

**C**　前两项合成一项，中间两项再合成一项，还剩最后一个 a。

</details>

**2. 一份词表里同时有 ab、bc。编码 abc 时谁先合并？**

- A. 取决于学到的合并顺序
- B. 永远先 ab
- C. 永远先 bc

<details>
<summary>核对答案与理由</summary>

**A**　这两个相邻对共享中间符号，先执行的规则会消掉另一个候选。

</details>

**3. 模板已含起始符，二次分词后出现了两个起始符，先查什么？**

- A. 模型隐藏宽度
- B. 有没有重复自动添加特殊符号
- C. 采样温度

<details>
<summary>核对答案与理由</summary>

**B**　把模板直接产生的编号与不自动加特殊符号的二次编码逐项对照。

</details>
<!-- /book -->

网页里独立实现一条合并规则。在 `labs/unit/tokenizer.py` 补完训练、编码与解码，运行 `python -m labs.check tokenizer`。第 9 章的算术模型会使用明列的字符词表，方便你把一次错误追到特定符号。

<!-- book:widget:actions -->
<a name="exercises"></a>

### 从一组数写到一个模块

每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。可以在网页判题，也可以在本地调用 `solve(*args)`。

<a name="exercise-tokenizer"></a>

#### 执行一条不重叠合并规则

给定整数词元序列、相邻编号对和新编号。按原序列从左到右替换，刚合成的编号不再参与本轮匹配。

- seq　非负整数序列。
- pair　恰好两个非负整数。
- code　非负整数，表示生成的新词元。

合并后的整数列表，保留未匹配符号的相对顺序。

```python
def solve(seq, pair, code):
    # 逐项读取，只有当还能读下一项时才比较编号对。
    raise NotImplementedError()
```

[打开本题，运行或提交代码](https://iur33.github.io/machine-learning-from-scratch/#tokenizer/ide/tokenizer)

**相邻出现**

输入　`[[1,2,1,2],[1,2],4]`

输出　`[4,4]`

两次替换互不重叠。

<details>
<summary>逐步提示</summary>

1. 逐项读取，只有当还能读下一项时才比较编号对。
2. 成功合并前进两格，未匹配前进一格。

</details>

<details>
<summary>查看本题 4 组测试</summary>

**相邻出现**

```json
{"input":[[1,2,1,2],[1,2],4],"expected":[4,4]}
```

两次替换互不重叠。

**重叠对**

```json
{"input":[[1,1,1],[1,1],9],"expected":[9,1]}
```

从最左边开始，第三项保留。

**单个符号**

```json
{"input":[[4],[4,5],6],"expected":[4]}
```

不能越界读取下一项。

**不能再合并**

```json
{"input":[[1,2,2],[1,2],1],"expected":[1,2]}
```

本轮不扫描刚写入的新编号。

</details>

<details>
<summary>核对参考实现</summary>

```python
def solve(seq, pair, code):
    result = []
    i = 0
    while i < len(seq):
        if seq[i:i+2] == pair:
            result.append(code)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result
```

</details>

**完整手写任务**　补全 [labs/unit/tokenizer.py](../../labs/unit/tokenizer.py)，从 仓库或练习包根目录运行 `python -m labs.check tokenizer`。参见[练习包说明](../../labs/README.md)。
<!-- /book -->

<a name="sources"></a>

## 参考与阅读建议

- [Sennrich 等，子词单元与稀有词](https://arxiv.org/pdf/1508.07909) 解释用相邻合并学习子词的动机。字节起点和并列约定由本节明确指定。
- [Hugging Face LLM Course，BPE](https://huggingface.co/learn/llm-course/chapter6/5) 参考了频数统计、学习和应用合并规则的分步顺序。
- [Transformers 对话模板指南](https://huggingface.co/docs/transformers/en/chat_templating) 用于核对生成提示、特殊符号和重复添加的问题。实际语料的边界仍须用选定模型的分词器检查。

<!-- book:footer -->
---

← 上一节 [4.6 FlashAttention](flash.md)　·　[全书目录](../../README.md#contents)　·　下一节 [5.2 词嵌入与困惑度](gpt.md) →
<!-- /book -->

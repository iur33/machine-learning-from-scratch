/** Keep the three independent PyTorch examples in sync with the book. */
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {index} from '../src/catalog.js'
import {readChapter} from './chapters.mjs'

process.chdir(fileURLToPath(new URL('..',import.meta.url)))
const args=process.argv.slice(2)
assert(!args.length||(args.length===1&&args[0]==='--write'),'node scripts/torch-notebooks.mjs [--write]')
const write=args.length===1

// Colab links use metadata.id. Notebook format 4.5 also requires the top-level cell id.
function cell(type,id,text){
  return {cell_type:type,id,metadata:{id},source:text.split(/(?<=\n)/)}
}
const note=(id,text)=>cell('markdown',id,text)
function example(topic,section){
  const blocks=readChapter(index[topic].file).split(/^## /m)
  const [body,...more]=blocks.filter(b=>b.split('\n',1)[0].endsWith('{#'+section+'}'))
  const id=topic+'-'+section
  assert(body&&!more.length,id+' needs exactly one section')
  const snippets=[...body.matchAll(/^```python\n([\s\S]*?)^```[ \t]*$/gm)]
    .map(m=>m[1]).filter(code=>/^import torch$/m.test(code))
  assert.equal(snippets.length,1,id+' needs exactly one standalone PyTorch snippet')
  return {...cell('code',id,snippets[0]),execution_count:null,outputs:[]}
}

const run='在 Colab 或已安装 PyTorch 的 Jupyter 中打开。选中代码框，按 `Shift + Enter` 运行。结果会出现在代码下方。只用 CPU 就够了。'
const lessons={
  axes:[
    note('axes-intro',`# 1.1　矩阵、转置与广播

${run} 两个代码框都能单独运行。

## 两套房怎样共用一组偏置

\`subtotal\` 是两套房的小计表。第一行是甲房，第二行是乙房。每行左边是售价调整（万元），右边是月租调整（百元）。\`torch.tensor\` 把这些数存成可以一起计算的张量。

先看甲房的月租。小计是 3，月租偏置是 −2，结果应该是 1。运行后在右上角找这个数。`),
    example('axes','broadcast'),
    note('axes-compare',`原例应得到两行，分别是 \`[6, 1]\` 和 \`[6, -3]\`。偏置 \`b\` 只有两个数，每一行都用它们给售价加 1、给月租减 2。这就是这里的**广播**。

试着修改上面的代码，每改一次就重新运行这一格。

1. 把偏置那行改成 \`b = torch.tensor([1, 0])\`。两行应变成 \`[6, 3]\` 和 \`[6, -1]\`。两套房的月租都增加了 200 元，售价没变。
2. 再改成 \`b = torch.tensor([[1], [-2]])\`。这次每行只有一个偏置，甲房两项都加 1，乙房两项都减 2。右上角变成了 4。代码能运行，但售价偏置加到了甲房的月租上。`),
    note('axes-multiply',`## 从三个特征算回甲房月租

下面重新定义了 \`b\`，上面的改动不会影响这里。\`X\` 有 2 行 3 列，每套房有 3 个特征。\`W\` 有 3 行 2 列，每列给出一套权重。\`@\` 做矩阵乘法，把 3 个特征与 3 个权重配对求和，得到 2 行 2 列的小计表。

Python 从 0 开始编号。\`[0, 1]\` 取第一行第二列，即甲房的月租。\`.item()\` 把这一格取成普通数字。`),
    example('axes','code'),
    note('axes-check',`原例依次打印 \`3.0\`、\`1.0\`、\`4100.0\`。小计 3 百元减去 2 百元，得到 1 百元。把这 100 元加到挂牌月租 4000 元上，就得到 4100 元。

把三行 \`print\` 中的 \`[0, 1]\` 全部改成 \`[1, 1]\`，再运行一次。乙房的小计是 −1，月租调整量是 −3，预测月租应为 3700 元。`)
  ],
  softmax:[
    note('softmax-intro',`# 1.3　Softmax 与多分类交叉熵

${run}

## 模型把狗认成了猫，三个分数该怎么调

\`z\` 有 1 行 3 列，表示一张图片对应猫、狗、车的三个分数。类别从 0 编号，所以 \`torch.tensor([1])\` 指第二类，也就是狗。这里把原始分数直接传给 \`F.cross_entropy\`，它会在内部完成对数归一化。

\`requires_grad=True\` 让 PyTorch 记录分数怎样参与计算。\`loss.backward()\` 从损失往回算，\`z.grad\` 保存损失对三个分数的偏导数，也就是梯度。`),
    example('softmax','code'),
    note('softmax-check',`原例的损失约为 **1.38629**，梯度按猫、狗、车的顺序为 \`[0.5, -0.75, 0.25]\`。狗的概率是 $1/4$，所以损失是 $-\\ln(1/4)$。狗对应的梯度是负数，单独把狗的分数调高一点，损失就会减小。

把 \`torch.tensor([1])\` 改成 \`torch.tensor([0])\`，其余保持不变，重新运行整个代码框。正确类别换成了猫，概率为 $1/2$。损失应降到约 **0.69315**，梯度变为 \`[-0.5, 0.25, 0.25]\`。比较两次输出，哪个位置的梯度变成了负数？`)
  ]
}

const metadata={
  kernelspec:{name:'python3',display_name:'Python 3',language:'python'},
  language_info:{name:'python'},
  colab:{provenance:[]}
}
if(write)mkdirSync('docs/notebooks',{recursive:true})
for(const [topic,cells] of Object.entries(lessons)){
  const path='docs/notebooks/'+topic+'.ipynb'
  assert.equal(new Set(cells.map(c=>c.id)).size,cells.length,path+' duplicate cell id')
  const body=JSON.stringify({nbformat:4,nbformat_minor:5,metadata,cells},null,2)+'\n'
  if(existsSync(path)&&readFileSync(path,'utf8')===body)continue
  assert(write,path+' is missing or stale. Run node scripts/torch-notebooks.mjs --write')
  writeFileSync(path,body)
}
console.log('PyTorch notebooks: 2 notebooks, 3 chapter examples, no stored output.')

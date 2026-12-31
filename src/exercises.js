// Inputs are literal function arguments. Expected outputs are fixed, independent
// of the Python reference used when the learner supplies their own input.
import extra from './tasks/index.js'
import {catalog} from './catalog.js'
import {checkTask} from './tasks/validate.js'
const core = {
  attention: [{
    id:'attention', label:'计算自注意力',file:'attention.py',
    goal:'给定查询、键和值，返回每个位置读回的向量。每一行是一个词元。先对每个查询计算缩放点积，再做稳定的 Softmax 和加权平均。',
    inputs:['q、k　T 行、每行 dₖ 个数。','v　T 行，宽度可以和键不同。','causal　为 true 时，第 i 行只能读第 0 到 i 行。'],
    output:'返回 T 行，每行与 v 一样宽。只返回加权结果，不返回权重。',
    hints:['固定一行查询，用 zip 对齐查询和键的特征。除以键宽的平方根。','若限制因果关系，直接截取 k[:i+1] 和 v[:i+1]。先减最大分数，再求指数。','zip(*v) 能取出值矩阵的各列。对每一列使用同一组权重。'],
    starter:`import math

def solve(q, k, v, causal):
    # q、k、v 均为二维列表
    out = []
    for i, query in enumerate(q):
        # 获取可见键，算出权重，读回一行
        pass
    return out`,
    ref:`import math

def solve(q, k, v, causal):
    out = []
    for i, query in enumerate(q):
        n = i + 1 if causal else len(k)
        scores = [sum(a*b for a,b in zip(query, key))
                  / math.sqrt(len(key)) for key in k[:n]]
        m = max(scores)
        w = [math.exp(s - m) for s in scores]
        out.append([sum(a*b for a,b in zip(w, col)) / sum(w)
                    for col in zip(*v[:n])])
    return out`,
    cases:[
      ['两词手算',[[[0],[1]],[[0],[Math.log(3)]],[[2,0],[0,4]],false],[[1,2],[.5,3]],'第一行平分，第二行分到 1/4 和 3/4。'],
      ['因果方向',[[[0],[1]],[[0],[Math.log(3)]],[[2,0],[0,4]],true],[[2,0],[.5,3]],'第一行只能读自己，第二行仍能读到两行。'],
      ['按键宽缩放',[[[1,0],[0,1]],[[1,0],[0,1]],[[1],[0]],false],[[.669761549],[.330238451]],'键宽为 2，分数要除以 √2。值宽只有 1。'],
      ['大分数',[[[1000],[1000]],[[1],[2]],[[1],[3]],true],[[1],[3]],'每行先减去最大分数，再取指数。'],
      ['三行不同宽度',[[[0],[0],[0]],[[1],[-2],[7]],[[2,1,0],[4,3,2],[9,5,4]],true],[[2,1,0],[3,2,1],[5,3,2]],'分数都相等时应得到可见值的算术平均。'],
      ['单个词元',[[[3,-1]],[[2,4]],[[7,-2,0]],false],[[7,-2,0]],'只有自己可读时，权重应为 1。']
    ]
  },{
    id:'project',label:'从输入生成 Q、K、V',file:'project.py',
    goal:'输入一个序列和三个右乘投影矩阵，返回查询、键和值三张表。这一步把数学记号 XW 和后续的注意力计算连接起来。',
    inputs:['x　T 行 D 列。','wq、wk　D 行，列数相同。','wv　D 行，列数可与 wq 不同。'],
    output:'返回三项列表 [Q, K, V]。这里给出的是数学右乘矩阵，无需使用 PyTorch 的存储方向。',
    hints:['输出的行数与 x 相同，列数来自对应的权重矩阵。','将 zip(*w) 变成列表以便多次遍历。对输入行和权重列做内积。'],
    starter:`def solve(x, wq, wk, wv):
    def project(w):
        # 计算 x @ w，返回二维列表
        pass
    return [project(wq), project(wk), project(wv)]`,
    ref:`def solve(x, wq, wk, wv):
    def project(w):
        cols = list(zip(*w))
        return [[sum(a*b for a,b in zip(row,col))
                 for col in cols] for row in x]
    return [project(wq), project(wk), project(wv)]`,
    cases:[
      ['单位输入',[[[1,0],[0,1]],[[0],[1]],[[0],[Math.log(3)]],[[2,0],[0,4]]],[[[0],[1]],[[0],[Math.log(3)]],[[2,0],[0,4]]],'单位矩阵左乘后，三张表应与参数相同。'],
      ['非方阵',[[[2,1,-1],[0,1,0]],[[1,2],[0,-1],[2,0]],[[2,1],[1,0],[1,1]],[[3],[1],[1]]],[[[0,3],[0,-1]],[[4,1],[1,0]],[[6],[1]]],'D 是 3，被内积消掉，每张表保留 2 个词元。'],
      ['单行',[[[2]],[[3]],[[4]],[[1,-1]]],[[[6]],[[8]],[[2,-2]]],'留着词元轴。']
    ]
  }],
  lora:[{
    id:'lora',label:'计算低秩增量',file:'lora.py',
    goal:'给定一个输入向量、两个低秩因子和缩放超参数，先降维、再升维。只返回低秩分支给每个输出增加的量。',
    inputs:['x　长度为输入宽度的一维列表。','A　每行对应一个低秩方向，行数即 r。','B　每行对应一个输出，列数为 r。','alpha　标量，最后要按 alpha / r 缩放。'],
    output:'一维列表，长度和 B 的行数相同。不要加基础层输出。',
    hints:['先计算 A 每一行和 x 的内积，得到长度为 r 的向量。','同一个矩阵向量乘法可以用两次。第二次用 B，每行结果乘 alpha / len(A)。'],
    starter:`def solve(x, A, B, alpha):
    # 先算低维表示，再组合回输出宽度
    r = len(A)
    return []`,
    ref:`def solve(x, A, B, alpha):
    def matvec(matrix, vector):
        return [sum(a*b for a,b in zip(row, vector))
                for row in matrix]
    u = matvec(A, x)
    return [alpha * y / len(A) for y in matvec(B, u)]`,
    cases:[
      ['沿用手算',[[2,1,1],[[1,2,-1]],[[1],[-1]],2],[6,-6],'输出是增量。低维数是 3，缩放系数为 2。'],
      ['三个输出',[[2,1,1],[[1,2,-1]],[[1],[-1],[2]],1],[3,-3,6],'B 有 3 行，结果也应该有 3 项。'],
      ['秩为二',[[2,3],[[1,0],[0,1]],[[1,2],[0,-2]],4],[16,-12],'秩为 2，缩放系数是 4/2。'],
      ['初始零增量',[[1,2],[[1,1]],[[0],[0]],8],[0,0],'B 从零开始，整个分支输出为零。'],
      ['非方阵与分数',[[2,-1,1],[[1,0,1],[0,1,0]],[[1,-2],[0,3],[2,2]],1],[2.5,-1.5,2],'低维表示为 [3, -1]，最后乘 0.5。']
    ]
  },{
    id:'merge',label:'合并推理权重',file:'merge.py',
    goal:'给出冻结权重 W 和两个低秩因子，返回可以直接交给普通线性层的合并权重。保持输出单元在行，不要改写传入的 W。',
    inputs:['W　输出宽度行、输入宽度列。','A、B　形状为 [r, 输入宽度] 和 [输出宽度, r]。','alpha　缩放超参数。'],
    output:'返回二维列表 W + (alpha / r) BA，形状与 W 相同。这里只合并权重，不加偏置。',
    hints:['BA 的第 i 行第 j 列，是 B 的第 i 行和 A 的第 j 列的内积。','为每个元素新建结果，再加上 W 的同一元素。'],
    starter:`def solve(W, A, B, alpha):
    r = len(A)
    # 别把增量加到 W 两次
    return []`,
    ref:`def solve(W, A, B, alpha):
    cols = list(zip(*A))
    s = alpha / len(A)
    return [[w + s * sum(c*d for c,d in zip(b, col))
             for w, col in zip(row, cols)]
            for row, b in zip(W, B)]`,
    cases:[
      ['两行三列',[[[1,0,-1],[0,2,1]],[[1,2,-1]],[[1],[-1]],2],[[3,4,-3],[-2,-2,3]],'核对合并后的第一行是否为 [3, 4, -3]。'],
      ['多方向',[[[1,2],[3,4]],[[1,-1],[0,2]],[[1,2],[2,-1]],3],[[2.5,6.5],[6,-2]],'先算 BA，得到 [[1,3],[2,-4]]，缩放 1.5 倍。'],
      ['零分支',[[[0,1]],[[2,3]],[[0]],4],[[0,1]],'B 为零，合并结果必须等于 W。']
    ]
  }]
}
export const exercises=Object.fromEntries(catalog.filter(c=>core[c.id]||extra[c.id]).map(c=>[c.id,core[c.id]||[extra[c.id]]]))
export const freeStarter = `# 每次 input() 读取输入框的一行
a, b = map(float, input().split())
print(a + b)`

const vector = a => Array.isArray(a) && a.length >= 1 && a.length <= 48 && a.every(v => Number.isFinite(v) && Math.abs(v) <= 1e6)
const matrix = m => Array.isArray(m) && m.length >= 1 && m.length <= 48 && m.every(r=>vector(r)&&r.length===m[0].length)
export function validate(id, input){
  if(Object.hasOwn(extra,id))return checkTask(extra[id],input)
  if (!Array.isArray(input) || input.length!==4) return '请提供恰好 4 个参数，放在一个 JSON 数组内。'
  const [x,a,b,y]=input
  if (!matrix(a)|| !matrix(b)|| (id==='lora' ? !vector(x) : !matrix(x))) return '请提供非空、等宽的数值列表。每个轴至多 48 项，数值绝对值不超过一百万。'
  if (id==='attention') {
    if(typeof y!=='boolean')return '最后一个参数为 true 或 false。'
    if(x.length!==a.length||a.length!==b.length||x[0].length!==a[0].length)return 'Q、K、V 行数要相同，Q 和 K 的列数也必须相同。'
  } else if(id==='project'){
    if(!matrix(y)||[a,b,y].some(m=>m.length!==x[0].length)||a[0].length!==b[0].length)return '每个权重的行数等于输入列数，Q 和 K 的宽度相同。'
  } else {
    if(!Number.isFinite(y)|| Math.abs(y)>1e6)return 'alpha 应为数值，绝对值不超过一百万。'
    if(a.length!==b[0].length||(id==='lora'? x.length!==a[0].length : (x[0].length!==a[0].length||x.length!==b.length)))return '请核对维度。B 的列数应等于 A 的行数，A 的列数对应输入宽度，B 的行数对应输出宽度。'
  }
  return ''
}
// Derive the visible order from the exact stub, including grouped parameters.
export function parameters(code){
  const definition=code.match(/^def solve\(([^)]*)\)/m)
  if(!definition)throw Error('Missing solve signature')
  return definition[1].split(',').map(k=>k.trim())
}
// Count, byte, token ID and mask outputs are discrete. Never let a large
// relative tolerance hide a one-byte error or a wrong discrete decision.
const whole=new Set(['mask','tokenizer','minigpt','sft','memory','debug'])
const slots={moe:[1],design:[0,1,2],alignment:[0,1,2],interview:[0]}
export function ruleText(id){
  const floats='浮点数允许 10⁻⁶ 绝对误差加 10⁻⁶ 相对误差。'
  if(whole.has(id))return '各项数值必须完全一致。'
  if(Object.hasOwn(slots,id))return '计数、编号和判断值必须完全一致。'+floats
  return floats
}
export function difference(a,b,id='',path='返回值',exact=whole.has(id)){
  if(Array.isArray(b)){
    if(!Array.isArray(a))return path+' 应为列表。'
    if(a.length!==b.length)return path+' 期望 '+b.length+' 项，得到 '+a.length+' 项。'
    for(let i=0;i<b.length;i++){const msg=difference(a[i],b[i],id,path+'['+i+']',exact||(path==='返回值'&&slots[id]?.includes(i))); if(msg)return msg}
    return ''
  }
  if(!Number.isFinite(a)||!Number.isFinite(b))return path+' 应是有限数值。'
  if(exact)return a===b?'':path+' 期望 '+b+'，得到 '+a+'。此项须完全一致。'
  return Math.abs(a-b)<=1e-6*(1+Math.abs(b))?'':path+' 期望 '+Number(b.toPrecision(7))+'，得到 '+Number(a.toPrecision(7))+'。'
}

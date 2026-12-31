// Each execution gets its own worker and fresh MicroPython interpreter.
import {workerSource,wasm} from '../.generated/worker'
export function run(data,onResults,onError){
  let worker,url,timeout,done=false
  const dispose=()=>{
    if(done)return
    done=true;clearTimeout(timeout)
    worker?.terminate()
    if(url)URL.revokeObjectURL(url)
  }
  const fail=message=>{if(!done){dispose();onError(message)}}
  try{
    url=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}))
    worker=new Worker(url,{type:'classic',name:'handbook-python'})
    timeout=setTimeout(()=>fail('运行超过 8 秒，已停止。检查循环是否有结束条件。'),8000)
    worker.onerror=e=>{
      e.preventDefault()
      fail('解释器未启动，请使用支持 WebAssembly 和 Worker 的新版浏览器。'+(e.message||''))
    }
    worker.onmessage=({data:result})=>{
      if(done)return
      if(result?.fatal){fail(result.fatal);return}
      if(!Array.isArray(result?.results)||result.results.length!==data.inputs.length)return
      dispose();onResults(result.results)
    }
    worker.postMessage({...data,wasm})
  }catch(e){fail(e.message)}
  return dispose
}
export function explain(text,native=false){
  if(native&&/ImportError|ModuleNotFoundError/.test(text))
    return '本机 Python 无法导入这个包。请核对包名和构建手册时所选的环境。\n'+text
  const issues=[
    ['IndentationError','请检查缩进。每层向右缩进四个空格。'],
    ['SyntaxError','检查报错行及上一行的括号、冒号和全角标点。'],
    ['TypeError','检查参数个数、列表层级和数值类型。'],
    ['EOFError','输入的行数不够。每次 input() 都会读走一行。'],
    ['NameError','找不到这个名字。检查拼写，使用变量前先在本段代码里给它赋值。'],
    ['IndexError','下标越界，首个元素的编号是 0。'],
    ['ImportError','浏览器里仅有轻量 Python 环境。PyTorch 与 NumPy 请在外部环境运行。'],
    ['ZeroDivisionError','分母是零。检查可用元素数量和归一化。'],
    ['MemoryError','内置解释器适合小样例，请缩小数据规模。'],
    ['OverflowError','数值溢出。计算指数前，试试减去本行最大值。']
  ]
  const found=issues.find(([key])=>text.includes(key))
  return (found?found[1]+'\n':'')+text
}

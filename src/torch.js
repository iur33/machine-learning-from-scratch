// Only the trusted bundled page has a native handler. A public web page never
// connects to a local server or receives the reader's Python environment.
const bridge=globalThis.webkit?.messageHandlers?.handbookPython
export const nativeTorch=!!bridge && globalThis.location?.protocol==='file:'
let serial=0
export function runTorch({code,inputs},finish,fail){
  if(!nativeTorch){fail('请用本机 PyTorch 版打开手册。');return}
  const id=String(++serial)
  let done=false
  bridge.postMessage({action:'run',id,code,input:inputs[0]}).then(result=>{
    if(done)return
    done=true
    if(typeof result.actual==='string')result.actual=result.actual.trimEnd()
    finish([result])
  },()=>{
    if(done)return
    done=true
    fail('本机 Python 未能启动。请检查 PyTorch 环境或重新打开手册。')
  })
  return ()=>{
    if(done)return
    done=true
    bridge.postMessage({action:'stop',id}).catch(()=>{})
  }
}

// A notebook is a portable copy of the current code. No edits are uploaded.
export function notebook(code){
  return JSON.stringify({nbformat:4,nbformat_minor:5,
    metadata:{kernelspec:{name:'python3',display_name:'Python 3',language:'python'}},
    cells:[{id:'handbook-example',cell_type:'code',metadata:{},execution_count:null,outputs:[],source:code}]},null,2)
}

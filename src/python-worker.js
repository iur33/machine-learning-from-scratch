// One fresh worker per run. Only strings and JSON values cross the boundary.
globalThis.onmessage=async ({data})=>{
 const {code,inputs,wasm,free=false,ref}=data
 let byteCount=0
 const send=globalThis.postMessage.bind(globalThis)
 // Collect bytes, not lines. print(..., end='') and CJK text must both survive.
 const bytes=new Uint8Array(16384),decoder=new TextDecoder()
 const append=s=>{if(byteCount<bytes.length)bytes[byteCount]=s[0];byteCount++}
 const output=()=>decoder.decode(bytes.subarray(0,byteCount)).replace(/\r\n/g,'\n')
 try{
  globalThis.mpbuf=Uint8Array.from(atob(wasm),c=>c.charCodeAt(0))
  const py=await loadMicroPython({heapsize:4194304,linebuffer:false,stdout:append,stderr:append})
  py.runPython(`
import json
def invoke(code, raw, free):
    lines = iter(raw.splitlines())
    def read(prompt=""):
        if prompt:
            print(prompt,end="")
        try:
            return next(lines)
        except StopIteration:
            raise EOFError("标准输入已读完，请检查 input() 的调用次数")
    ns = {"__name__":"__main__", "input":read}
    exec(code, ns)
    if free:
        return ""
    if "solve" not in ns:
        raise ValueError("练习需要定义 solve 函数")
    return json.dumps(ns["solve"](*json.loads(raw)))
`)
  const call=py.globals.get('invoke')
  function run(source,raw){
   byteCount=0
   const value=call(source,raw,free)
   if(byteCount>bytes.length)throw Error('输出超过 16 KB，请减少打印内容。此次不判为通过。')
   if(free)return output().trimEnd()
   if(value.length>16000)throw Error('返回值过长，请检查输入与循环。')
   try{return JSON.parse(value)}
   catch{throw Error('请返回有限数值或由数值组成的列表，检查是否除以零或溢出。')}
  }
  const results=[]
  for(let index=0;index<inputs.length;index++){
   const raw=free?inputs[index]:JSON.stringify(inputs[index])
   let expected
   if(ref){
    try{expected=run(ref,raw)}
    catch(e){throw Error('自定义输入不符合题目要求。请核对参数、维度和取值范围。\n'+e.message)}
   }
   const source=Array.isArray(code)?code[index]:code
   try{results.push({actual:run(source,raw),expected,log:free?'':output()})}
   catch(e){results.push({error:String(e.message||e).slice(0,1800),expected,log:output()})}
  }
  send({results})
 }catch(e){send({fatal:String(e.message||e).slice(0,1800)})}
}

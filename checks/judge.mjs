import assert from 'node:assert/strict'
import {Worker} from 'node:worker_threads'
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {workerSource,wasm} from '../.generated/worker.js'
import {exercises,validate,difference,parameters} from '../src/exercises.js'
import {exampleResult} from '../scripts/expected.mjs'
import {readChapter} from '../scripts/chapters.mjs'
const tmp=mkdtempSync(join(tmpdir(),'book-worker-'))
const dest=join(tmp,'test.mjs')
writeFileSync(dest,'process.argv[1]="handbook-host.cjs";import {parentPort} from "node:worker_threads";globalThis.postMessage=x=>parentPort.postMessage(x);parentPort.on("message",data=>globalThis.onmessage({data}));\n'+workerSource)
async function invoke(args){
  const worker=new Worker(dest)
  let timeout
  try{
    const result=await new Promise((resolve,reject)=>{
      timeout=setTimeout(()=>reject(Error('worker timed out')),10000)
      worker.once('message',resolve).once('error',reject)
      worker.postMessage({...args,wasm})
    })
    assert(!result.fatal,result.fatal)
    return result.results
  }finally{clearTimeout(timeout);await worker.terminate()}
}
try{
  // Check the exact listings and suggested edits in the first lesson's free editor.
  const chapter=readChapter('docs/chapters/axes.md')
  const snippets=[...chapter.matchAll(/^```python\n([\s\S]*?)^```/gm)].map(m=>m[1])
  const demo=snippets.find(c=>c.startsWith('features = [1, 2, -1]'))
  const rows=snippets.find(c=>c.startsWith('X = [[1, 2, -1]'))
  const bias=snippets.find(c=>c.startsWith('b = [1, -2]'))
  assert(demo&&rows&&bias,'Missing first-lesson listing')
  for(const [code,want] of [
    [demo,'3 1 4100'],[demo.replace('[1, 2, -1]','[1, 2, 0]'),'5 3 4300'],
    [rows,'[1, 2, -1]\n[[1, 2, -1]]'],
    [rows.replace('X[0]','X[1]').replace('X[0:1]','X[1:2]'),'[3, 0, 1]\n[[3, 0, 1]]'],
    [bias,'6 1\n6 -3'],[bias.replace('[1, -2]','[1, 0]'),'6 3\n6 -1']
  ]){
    const [out]=await invoke({inputs:[''],code,free:true})
    assert.equal(out.actual,want,out.error)
  }
  // Verify static readers see exactly what the four runnable examples print.
  for(const [topic,part,code,input] of [
    ['axes','matrix',demo,''],['axes','layout',rows,''],['axes','broadcast',bias,''],
    ['setup','judge',readChapter('docs/guide/setup.md').match(/<!-- run-python:3 7 -->\n```python\n([\s\S]*?)\n```/)[1],'3 7']
  ]){
    const [result]=await invoke({inputs:[input],code,free:true})
    assert.equal(result.actual,exampleResult(topic,part,1).output,topic+'/'+part+' stale output')
  }
  let count=0
  for(const ex of Object.values(exercises).flat()){
    const inputs=ex.cases.map(x=>x[1])
    const names=parameters(ex.starter)
    assert.deepEqual(names,parameters(ex.ref),ex.id)
    assert(inputs.every(args=>args.length===names.length),ex.id)
    assert(validate(ex.id,[]))
    const ok=await invoke({inputs,code:ex.ref})
    const blank=await invoke({inputs,code:ex.starter})
    ex.cases.forEach(([name,args,value],i)=>{
      assert.equal(validate(ex.id,args),'')
      assert(!ok[i].error,ok[i].error)
      assert.equal(difference(ok[i].actual,value,ex.id),'',ex.id+' '+name+': '+JSON.stringify(ok[i]))
      assert(blank[i].error||difference(blank[i].actual,value,ex.id),name)
      count++
    })
  }
  const res=await invoke({inputs:['猫\n3 4'],code:'print(input(),end=" ")\nprint(sum(map(int,input().split())))',free:true})
  assert.equal(res[0].actual,'猫 7')
  assert(difference([[false]],[[0]]))
  assert(difference([84000000001],[84000000000],'memory').includes('84000000001'))
  assert(difference([1e-7,[1,3.00000001]],[0,[1,3]],'moe'))
  assert(!difference([1e-7,[1,3]],[0,[1,3]],'moe'))
  assert(difference([1.0000001,0,1,.25],[1,0,1,.25],'design'))
  assert(!difference([1,0,1,.25000001],[1,0,1,.25],'design'))
  assert(difference([3.00000001],[3],'tokenizer'))
  assert(!difference([3.00000001],[3],'lora'))
  assert(difference([[1,2]],[[1],[2]]))
  console.log('MicroPython:',count,'fixed cases, blank starters, error handling & UTF-8 passed.')
}finally{rmSync(tmp,{recursive:true,force:true})}

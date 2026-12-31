// Run in the bundled WKWebView with a temporary data store and no visible window.
const q=(s,root=document)=>root.querySelector(s)
const wait=async (condition,label,tries=200)=>{
  for(let i=0;i<tries;i++){
    const value=condition()
    if(value)return value
    await new Promise(resolve=>setTimeout(resolve,75))
  }
  throw Error('Timeout: '+label+' on '+location.hash)
}
const check=(ok,text)=>{if(!ok)throw Error(text)}
const fill=(node,text)=>{node.value=text;node.dispatchEvent(new Event('input',{bubbles:true}))}
async function execute(box,text){
  if(text!==undefined){
    if(!q('[data-code]',box))q('[data-edit]',box).click()
    fill(await wait(()=>q('[data-code]',box),'editor'),text)
  }
  q('[data-run]',box).click()
  await Promise.resolve()
  await wait(()=>!q('[data-stop]',box)&&q('[data-output]',box),'output')
  return q('[data-output]',box).textContent.trim()
}
const first=await wait(()=>q('#axes-broadcast [data-runtime="torch"] [data-run]'),'first launch')
const box=first.closest('.listing')
check(location.hash==='#axes/broadcast/tensor','Opening location: '+location.hash)
check(!q('[data-expected]',box),'Native PyTorch must show real output only')
const code=q('pre code',box).textContent
await Promise.race([document.fonts.ready,new Promise(resolve=>setTimeout(resolve,250))])
box.scrollIntoView({block:'center'})
const fragment=document.createRange()
fragment.selectNodeContents(q('pre code',box))
getSelection().removeAllRanges()
getSelection().addRange(fragment)
check(getSelection()?.toString().trim()===code.trim(),'Selected text')
const annotate=await wait(()=>q('[data-annotate]'),'selection button',24)
annotate.click()
fill(await wait(()=>q('[data-note-input]'),'annotation editor'),'为什么按列相加？')
await wait(()=>q('[data-note-save]:not(:disabled)'),'save annotation')
q('[data-note-save]').click()
await wait(()=>!q('[data-note-input]'),'annotation saved')
q('[data-notes]').click()
await wait(()=>q('[data-note-item]')?.textContent.includes('为什么按列相加？'),'saved note in library')
check(q('[data-note-jump]').textContent===code.trim(),'Quoted code')
q('.annotations .pop-head button').click()
await wait(()=>!q('.annotations[open]'),'notes closed')
check(q('pre code',box).textContent===code,'Code changed while annotating')
const compact=text=>text.replace(/\s+/g,'')
const result=await execute(box)
check(compact(result)==='tensor([[6,1],[6,-3]])',result)
const byColumn=await execute(box,code.replace('[1, -2]','[1, 0]'))
check(compact(byColumn)==='tensor([[6,3],[6,-1]])',byColumn)
const byRow=await execute(box,code.replace('[1, -2]','[[1], [-2]]'))
check(compact(byRow)==='tensor([[6,4],[3,-3]])',byRow)
const bad=await execute(box,code.replace('[1, -2]','[1, 2, 3]'))
check(bad.includes('第 4 行')&&bad.includes('RuntimeError'),bad)
q('[data-reset]',box).click()
const other=await execute(q('#axes-code [data-runtime="torch"]'))
check(other==='3.0\n1.0\n4100.0',other)
const plain=await execute(q('#axes-broadcast [data-runtime="python"]'))
check(plain==='6 1\n6 -3',plain)
const moduleBox=q('#axes-code .example[data-module="axes"]')
check(!q('[data-expected]',moduleBox),'An editable reference must not retain a static output')
const moduleCode=q('pre code',moduleBox).textContent
const affine=await execute(moduleBox,moduleCode+'\nprint(affine.__name__)')
check(affine==='affine',affine)
location.hash='softmax/code/tensor'
const loss=await execute(await wait(()=>q('#softmax-code [data-runtime="torch"]'),'softmax'))
check(loss.includes('1.38629')&&loss.includes('-0.7500'),loss)
location.hash='axes/ide/axes'
const free=await wait(()=>q('.switcher button:last-child')&&q('.CodeMirror')?.CodeMirror,'workspace')
q('.switcher button:last-child').click()
await wait(()=>q('.control-line small')?.textContent.includes('PyTorch'),'free')
free.setValue('import torch\nprint(torch.__version__)\nprint(torch.tensor([int(x) for x in input().split()]).sum().item())')
fill(q('.input-side textarea'),'4 8')
q('.control-line button.primary').click()
const output=await wait(()=>q('.output-side pre')?.textContent,'free result')
check(output.trimEnd().endsWith('\n12'),output)
free.setValue('while True:\n    pass')
q('.control-line button.primary').click()
const stop=await wait(()=>q('.control-line .stop'),'stop')
stop.click()
await wait(()=>q('.output-side pre')?.textContent.includes('已停止'),'cancel')
return 'WKWebView · PyTorch '+output.split('\n')[0]+' · broadcast, edits, error line, matmul, reference, softmax, free input and stop OK'

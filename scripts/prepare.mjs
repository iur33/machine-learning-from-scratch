import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {zipSync,strToU8,deflateSync} from 'fflate'
import katex from 'katex'
import MarkdownIt from 'markdown-it'
import hljs from 'highlight.js/lib/core'
import python from 'highlight.js/lib/languages/python'
import bash from 'highlight.js/lib/languages/bash'
import {readChapter} from './chapters.mjs'
import {exampleResult,moduleResult} from './expected.mjs'
import {catalog,guidePages} from '../src/catalog.js'
import {exercises,validate} from '../src/exercises.js'
hljs.registerLanguage('python',python)
hljs.registerLanguage('bash',bash)
const root=fileURLToPath(new URL('..',import.meta.url))
process.chdir(root)
const read=p=>fs.readFileSync(p,'utf8')
const base64=p=>fs.readFileSync(p).toString('base64')
function write(p,data){
  fs.mkdirSync(path.dirname(p),{recursive:true})
  fs.writeFileSync(p,data)
}
const notes=JSON.parse(read('scripts/figure-notes.json'))
const meta=[...catalog,...guidePages].filter(v=>!process.env.HANDBOOK_PARTIAL||fs.existsSync(v.file))
const home=meta.find(c=>c.id==='guide')||meta[0]
const widgets=new Set(['references','map','flow','branch','budget','steps','matrix','heat','questions','actions','transfer',
  'route','affine','affine-grad','graph','canyon','norm','conv','embedding','windows','targets','field','schedule','learncurve','memorypath','split','visibility','rope','residual','cache','shift','memory','clip','actors','paths','softmax','groups','workflow','diagnose','checkpoints','results','flash','bpe','moe','bellman','gae','roc','rnn','decode','quant','tree','activations','precision','bandit','passk','margin','tunechart','preferences','sampling','triage','viva','likelihood','divergence'])
let displayCount=0,inlineCount=0
function display(tex){
  // Keep TeX intact for copying. Independent expressions separated by an
  // outer quad may wrap on narrow screens. Never split an aligned group.
  math(tex,true)
  const pieces=tex.includes('\\begin{aligned}')?[tex]:tex.split(/(?<=,|\\end\{cases\}\n|\\end\{bmatrix\}\n|\n)\\q{1,2}uad(?![a-z])\s*/)
  return pieces.map(x=>math(x.trim(),true)).join(' ')
}
const md=new MarkdownIt({html:false, linkify:false, typographer:false})
const escape=md.utils.escapeHtml
const math=(tex,displayMode)=>katex.renderToString(tex,{displayMode,trust:false,throwOnError:true,strict:'error',output:'htmlAndMathml'})
md.inline.ruler.before('escape','inlineMath',(s,silent)=>{
  const i=s.pos
  if(s.src[i]!=='$'||s.src[i+1]==='$')return false
  const end=s.src.indexOf('$',i+1)
  if(end<=i+1||end>=s.posMax)return false
  if(!silent){
    const token=s.push('inlineMath','math',0)
    token.content=s.src.slice(i+1,end)
  }
  s.pos=end+1
  return true
})
md.renderer.rules.inlineMath=(tokens,i)=>{
  inlineCount++
  return math(tokens[i].content,false)
}
md.renderer.rules.link_open=(tokens,i,opt,env,renderer)=>{
  const t=tokens[i],url=t.attrGet('href')
  assert(url.startsWith('https://')||url.startsWith('#'),url)
  if(url.startsWith('https://')){t.attrSet('target','_blank');t.attrSet('rel','noopener noreferrer')}
  return renderer.renderToken(tokens,i,opt)
}
md.renderer.rules.table_open=()=>'<div class="table-scroll" tabindex="0"><table>'
md.renderer.rules.table_close=()=>'</table></div><div class="pan-hint">表格可横向滚动　↔</div>'
const copyButton=(label='复制')=>'<button type="button" data-copy>'+label+'</button>'
function listing(code,language,result,name,torch=false){
  const lang=language||'python'
  const wrap=lang==='bash'||torch
  const environment=lang==='python'&&!torch&&/^(?:import torch\b|from torch\b)/m.test(code)?' · 需 PyTorch':''
  const control='<button type="button" data-wrap aria-pressed="'+wrap+'">'+(wrap?'取消换行':'自动换行')+'</button>'
  const expected='<div class="expected" data-expected><strong>'+escape(result.label)+'</strong>'+
    (result.output?'<samp>'+escape(result.output)+'</samp>':'')+
    (result.note?'<div>'+escape(result.note)+'</div>':'')+'</div>'
  return '<div class="listing'+(wrap?' wrapping':'')+'"'+(torch?' data-runtime="torch"':'')+'><div class="code-header"><span>'+escape((name||lang)+environment)+'</span>'+control+copyButton('复制代码')+'</div><pre tabindex="0"><code class="hljs">'+hljs.highlight(code.trimEnd(),{language:lang}).value+'</code></pre>'+expected+'</div>'
}
md.renderer.rules.fence=()=>{throw Error('Unrecognized listing. Use a Python or Bash fence.')}
function parts(body,id,key){
  const result=[]
  // Only self-contained examples explicitly marked in the manuscript can run.
  const exp=/^\$\$\n([\s\S]*?)\n\$\$\s*$|^<!-- (widget|code):([\w-]+) -->$|^(?:<!-- run-(python(?::(.*?))?|torch) -->\n)?```(python|bash)\n([\s\S]*?)^```[ \t]*$/gm
  let pos=0,ordinal=0
  function html(value){
    const last=result.at(-1)
    if(last?.html&&!last.module&&!last.example)last.html+=value
    else if(value)result.push({html:value})
  }
  for(const m of body.matchAll(exp)){
    html(md.render(body.slice(pos,m.index).trim()))
    pos=m.index+m[0].length
    if(m[1]){
      const tex=m[1].trim()
      displayCount++
      html('<div class="equation"><div class="formula" tabindex="0">'+display(tex)+'</div>'+
        '<details class="tex"><summary title="展开 LaTeX 公式源码">TeX</summary><div>'+copyButton('复制公式')+
        '<pre><code>'+escape(tex)+'</code></pre></div></details></div>')
    }else if(m[6]!==undefined){
      const lang=m[6],code=m[7].trimEnd(),torch=m[4]==='torch'
      const expected=exampleResult(id,key,++ordinal)
      if(!m[4]){
        html(listing(code,lang,expected))
        continue
      }
      assert(lang==='python'&&code&&id&&key&&!/^(?:import|from)\s+(numpy|labs)\b/m.test(code),'Inline examples must be self-contained')
      assert.equal(/^import torch\b/m.test(code),torch,'Match the run marker to the Python environment')
      const example={code,input:m[5]??'',highlighted:hljs.highlight(code,{language:'python'}).value}
      if(torch)result.push({example:{...example,torch:true},html:listing(code,lang,expected,'PyTorch',true)})
      else result.push({example})
    }else if(m[2]==='widget'){
      assert(widgets.has(m[3]),m[3])
      result.push({widget:m[3]})
    }else{
      assert(/^[a-z0-9_]+$/.test(m[3]),m[3])
      const code=read('labs/solutions/'+m[3]+'.py').trimEnd()
      const module={module:m[3],code,input:'',highlighted:hljs.highlight(code,{language:'python'}).value}
      result.push({module,html:listing(code,'python',moduleResult(m[3]),m[3]+'.py')})
    }
  }
  html(md.render(body.slice(pos).trim()))
  assert(!result.some(p=>p.html?.includes('&lt;!-- run-')),'Place the run marker immediately before a Python block')
  return result
}
export function prepare(){
  displayCount=inlineCount=0
  const lessons={}
  fs.mkdirSync('docs/.generated/pages',{recursive:true})
  const pageNames=new Set(meta.map(c=>(c.id===home.id?'index':c.id)+'.md'))
  for(const f of fs.readdirSync('docs/.generated/pages')){
    if(/^[a-z0-9-]+\.md$/.test(f)&&!pageNames.has(f))fs.unlinkSync('docs/.generated/pages/'+f)
  }
  const inventory={}, compressed={}, quizzes={}
  for(const {id,no,group,file,short,pre} of meta){
    const raw=readChapter(file).trim()
    if(fs.existsSync('docs/checks/'+id+'.json')){
      const qs=JSON.parse(read('docs/checks/'+id+'.json'))
      assert(qs.length>=2&&qs.length<=3&&qs.every(q=>q.length===4&&q[1].length===3&&Number.isInteger(q[2])&&q[2]>=0&&q[2]<=2&&q[3].length>6),id+' 自检题格式')
      quizzes[id]=qs
    }
    const [intro,...content]=raw.split(/^## /m)
    const [title,...lead]=intro.slice(2).split('\n')
    const label=['lora','attention'].includes(id)?short:title
    const cn=label===title?'':title.slice(label.length).trim()
    assert(title&&content.length>0,file)
    const sections=content.map(block=>{
      const [heading,...rest]=block.split('\n')
      const m=heading.match(/^(.+) \{#([a-z0-9-]+)\}$/)
      assert(m,heading)
      const body=rest.join('\n')
      const plain=body.replace(/<!--.*?-->/g,'').replace(/\$\$[\s\S]+?\$\$/g,' ').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').replace(/[\x60*$#]/g,'').replace(/\s+/g,' ').trim()
      return {title:m[1],id:m[2],parts:parts(body,id,m[2]),text:plain}
    })
    assert(new Set(sections.map(x=>x.id)).size===sections.length)
    const minutes=Math.max(4,Math.round((raw.match(/[一-龥]/g)||[]).length/195+(raw.match(/^\$\$$/gm)||[]).length*.16))
    lessons[id]={id,no,group,title,short,label,cn,pre,minutes,lead:lead.join('\n').split('<!--')[0].trim(),intro:parts(lead.join('\n')),sections}
    const stub='---\ntitle: '+JSON.stringify(title)+'\nlesson: '+id+'\ndescription: '+JSON.stringify(lessons[id].lead)+'\n---\n'
    write('docs/.generated/pages/'+(id===home.id?'index':id)+'.md',stub)
    const {intro:headParts,sections:sectionList,...info}=lessons[id]
    // The same initial example travels with the interactive and static diagrams.
    if(no!=='00'){
      let serial=0
      for(const part of [...headParts,...sectionList.flatMap(s=>s.parts)]){
        if(!part.widget||part.widget==='actions'||part.widget==='questions')continue
        const key=id+'-'+(++serial)
        assert(notes[key]?.[1],file+' missing figure note for '+key)
        part.caption={number:no+'-'+serial,body:notes[key][1]}
      }
    }
    inventory[id]={...info,sections:sectionList.map(({parts,...section})=>section)}
    compressed[id]=Buffer.from(deflateSync(strToU8(JSON.stringify([headParts,...sectionList.map(s=>s.parts)])),{level:6})).toString('base64')
  }
  write('.generated/quiz.json',JSON.stringify(quizzes))
  write('.generated/chapters.json',JSON.stringify(lessons))
  write('.generated/book.js','export const catalog='+JSON.stringify(inventory)+'\nexport const sheets='+JSON.stringify(compressed)+'\n')
  for(const t of Object.values(exercises).flat())for(const [title,input] of t.cases)assert.equal(validate(t.id,input),'',title)
  const base='node_modules/katex/dist/'
  const fonts=read(base+'katex.min.css').replace(/src:url\((fonts\/[\w.-]+\.woff2)\)[^}]+/g,
    (_,p)=>'src:url(data:font/woff2;base64,'+base64(base+p)+') format("woff2")')
  assert(!/url\((?!data:)/.test(fonts))
  write('.generated/katex.css',fonts)
  // The upstream loader would fetch the binary via a URL. Inject it instead
  // so the exact same worker can start in a file:// document.
  let loader=read('vendor/python/micropython.mjs')
  for(const [before,after] of [
    ['if(!binary&&!isFileURI(binaryFile)&&!ENVIRONMENT_IS_NODE)','if(false)'],
    ['var binary=await getWasmBinary(binaryFile)','var binary=globalThis.mpbuf']
  ]){assert.equal(loader.split(before).length,2);loader=loader.replace(before,after)}
  // Chrome blocks module workers created at opaque file: origins. Wrap the
  // same loader as a classic worker. Its wasm binary is already embedded.
  assert(loader.includes('export default _createMicroPythonModule;export async function loadMicroPython('))
  loader=loader.replace('export default _createMicroPythonModule;export async function loadMicroPython(','async function loadMicroPython(')
    .replaceAll('import.meta.url',"(globalThis.location?.href || 'file:///handbook-worker.mjs')")
  const runtime='(async()=>{\n'+loader+'\n'+read('src/python-worker.js')+'\n})()'
  write('.generated/worker.js','export const workerSource='+JSON.stringify(runtime)+'\nexport const wasm='+JSON.stringify(base64('vendor/python/micropython.wasm'))+'\n')
  // Always package the reviewed files, never the reader's local experiments.
  const entries=Object.create(null)
  const approved=JSON.parse(read('scripts/bundle.json'))
  for(const p of approved){
    assert(/^(labs|projects)\/[a-zA-Z0-9_./-]+$/.test(p)&&!p.includes('..'),p)
    assert.equal(fs.realpathSync(p),path.resolve(p),'No linked files in the exercise archive')
    const key=p==='labs/README.md'?'README.md':p
    assert(!Object.hasOwn(entries,key),p)
    entries[key]=strToU8(read(p))
  }
  for(const f of ['LICENSE','LICENSE-DOCS','COPYING.md','pyproject.toml'])entries[f]=fs.readFileSync(f)
  const zip=zipSync(entries,{level:7,mtime:new Date(2026,11,31)})
  write('dist/pytorch-labs.zip',zip)
  write('.generated/package.js','export const exerciseZip='+JSON.stringify(Buffer.from(zip).toString('base64'))+'\n')
  console.log('Book:',Object.keys(lessons).length,'pages,',displayCount,'block formulas,',inlineCount,'inline formulas.')
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))prepare()

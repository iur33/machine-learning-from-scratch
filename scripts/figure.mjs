/** Render selected illustrations directly from Vue. Only --watch opens a loopback listener. */
import {existsSync,readFileSync,writeFileSync,mkdirSync,renameSync,watch} from 'node:fs'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {dirname,resolve} from 'node:path'
import assert from 'node:assert/strict'
import {catalog} from '../src/catalog.js'
import {readChapter} from './chapters.mjs'

const start=performance.now()
process.chdir(fileURLToPath(new URL('..',import.meta.url)))
const args=new Set(process.argv.slice(2))
const save=args.delete('--write'),live=args.delete('--watch')
args.delete('--')
const read=path=>readFileSync(path,'utf8')
const out='dist/figure-preview'
const usage='pnpm figure 4.1-2 [--watch] [--write]   ·   pnpm figure 1.1 softmax-1   ·   pnpm figure --list'
if(args.has('--help')||!args.size){console.log(usage);process.exit(args.size?0:1)}
const noteFile='scripts/figure-notes.json'
const notes=()=>JSON.parse(read(noteFile))
function selection(){
  const labels=notes()
  const found=new Map()
  for(const arg of args){
    const [,id,number]=arg.match(/^([a-z]+|\d+\.\d+)(?:-([1-9]\d*))?$/)||[]
    const chapter=catalog.find(c=>c.no===id||c.id===id)
    if(!chapter)throw Error('找不到章节 '+arg+'\n'+usage)
    const body=readChapter(chapter.file)
    const diagrams=[...body.matchAll(/^<!-- widget:(?!questions |actions )([\w-]+) -->$/gm)]
    for(const [i,match] of diagrams.entries()){
      if(number&&+number!==i+1)continue
      const key=chapter.id+'-'+(i+1)
      const [label,caption]=labels[key]||[]
      assert(label&&caption,key+' 缺少图注')
      found.set(key,{key,label,caption,no:chapter.no+'-'+(i+1),topic:chapter.id,name:match[1],
        intro:!/^## /m.test(body.slice(0,match.index))})
    }
    if(!diagrams.length||+number>diagrams.length)throw Error('找不到图 '+arg+'。本节共有 '+diagrams.length+' 张图')
  }
  return [...found.values()]
}
if(args.has('--list')){
  for(const [key,[title]] of Object.entries(notes())){
    const [id,n]=key.split('-')
    console.log(catalog.find(c=>c.id===id).no+'-'+n,key,title)
  }
  process.exit(0)
}
selection() // Reject invalid targets before starting WebKit or touching build outputs.
const [{build},{default:vue},{webkit},{preview}]=await Promise.all([
  import('vite'),import('@vitejs/plugin-vue'),import('playwright-core'),import('./figure-preview.mjs')
])
// A clean checkout needs data imported by the shared reader components only once.
if(['quiz.json','katex.css','book.js','package.js'].some(name=>!existsSync('.generated/'+name))){
  const {prepare}=await import('./prepare.mjs')
  prepare()
}
function put(path,data){
  mkdirSync(dirname(path),{recursive:true})
  const tmp=path+'.'+process.pid+'.tmp'
  writeFileSync(tmp,data)
  renameSync(tmp,path)
}
const problems=[]
const browserPromise=webkit.launch()
const screens=[['figures',1360,1450,1.6],['compact',352,1900,2]]
const viewsPromise=browserPromise.then(browser=>Promise.all(screens.map(async ([kind,width,height,scale])=>{
  const page=await browser.newPage({offline:true,locale:'zh-CN',viewport:{width,height},deviceScaleFactor:scale})
  page.on('pageerror',e=>problems.push(e.message))
  page.on('request',r=>{if(/^https?:/.test(r.url()))problems.push('预览不应联网')})
  return {kind,page}
})))
const shell='<html lang="zh-CN"><body><div class="book" style="--reading-size:1"><div class="page"><aside class="rail"></aside><main id="reading"><article><div></div></article></main><aside class="outline"></aside></div></div></body></html>'
async function load(){
  const bundle=await build({
    configFile:false,plugins:[vue()],logLevel:'error',publicDir:false,
    define:{'process.env.NODE_ENV':'"production"'},
    build:{write:false,minify:false,target:'es2020',cssCodeSplit:false,reportCompressedSize:false,
      lib:{entry:'scripts/figure-entry.mjs',name:'FigurePreview',formats:['iife']}}
  })
  const {output}=Array.isArray(bundle)?bundle[0]:bundle
  const source=output.find(v=>v.type==='chunk').code
  const style=output.filter(v=>v.fileName.endsWith('.css')).map(v=>v.source).join('\n')
  const views=await viewsPromise
  await Promise.all(views.map(async ({page:p})=>{
    await p.goto('about:blank')
    await p.setContent('<!doctype html>'+shell)
    await p.addStyleTag({content:style+'\n*{transition:none!important;animation:none!important}'})
    await p.addScriptTag({content:source})
  }))
  return views
}
let last
async function render(since,labelsOnly=false){
  const items=selection()
  if(labelsOnly&&last){
    for(const [i,item] of items.entries()){
      assert(item.key===last[i].key)
      for(const [kind] of screens)item[kind]=last[i][kind]
    }
  }else{
    problems.length=0
    const views=await load()
    for(const item of items){
      const {name,topic,intro}=item
      await Promise.all(views.map(async ({page,kind})=>{
        await page.evaluate(async t=>{
          window.showExample(t)
          await document.fonts.ready
          await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))
        },{name,topic,intro})
        const target=page.locator('article .lesson-figure')
        assert.equal(await target.count(),1,item.key+' 缺少交互图')
        const result=await target.evaluate(el=>[el.clientWidth,el.scrollWidth,el.innerText])
        assert(result[0]>260&&result[1]<=result[0]+1&&!/NaN|undefined|Infinity/.test(result[2]),item.key+' '+kind+' 内容异常')
        item[kind]=await target.screenshot({animations:'disabled'})
      }))
    }
    assert.deepEqual(problems,[])
  }
  const html=preview(items)
  if(!labelsOnly)for(const item of items){
    for(const [kind] of screens){
      const file=kind+'/'+item.key+'.png'
      put(out+'/'+file,item[kind])
      if(save)put('docs/images/'+file,item[kind])
    }
  }
  last=items
  put(out+'/index.html',html)
  console.log(items.map(x=>x.no).join('、')+' · '+items.length+' 张图 × 2 种宽度 · '+((performance.now()-since)/1000).toFixed(2)+' 秒 · '+(labelsOnly?'只更新图注':save?'已替换对应 PNG':'仅预览'))
  return html
}
async function follow(html){
  const {createServer}=await import('node:http')
  const peers=new Set()
  const server=createServer((req,res)=>{
    if(req.url==='/changes'){
      res.writeHead(200,{'Content-Type':'text/event-stream','Cache-Control':'no-store'})
      res.write(': ready\n\n')
      peers.add(res)
      res.on('close',()=>peers.delete(res))
    }else if(req.url==='/'){
      res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'})
      res.end(html+'<script>new EventSource("/changes").onmessage=()=>location.reload()</script>')
    }else{res.writeHead(404);res.end()}
  })
  await new Promise((ok,fail)=>server.once('error',fail).listen(0,'127.0.0.1',ok))
  console.log('自动预览 http://127.0.0.1:'+server.address().port+'/  ·  Ctrl+C 停止')
  let busy=false,again=false,timer,dirty=false,closing=false
  async function refresh(){
    if(closing)return
    if(busy){again=true;return}
    busy=true
    const labelsOnly=!dirty
    dirty=false
    try{
      html=await render(performance.now(),labelsOnly)
      for(const peer of peers)peer.write('data: refresh\n\n')
    }catch(e){dirty=true;console.error('保留上次成功的预览。',e.message)}
    finally{busy=false;if(again){again=false;schedule()}}
  }
  function schedule(){if(closing)return;clearTimeout(timer);timer=setTimeout(refresh,90)}
  const files=new Set(selection().map(x=>x.topic+'.md'))
  const watchers=['src','projects','docs/chapters','scripts'].map(folder=>
    watch(folder,{recursive:folder==='src'||folder==='projects'},(_,name)=>{
      if(folder==='scripts'&&name==='figure-notes.json')return schedule()
      if(!name||(folder==='docs/chapters'&&files.has(name))||
         (folder==='src'&&/\.(vue|css|js)$/.test(name))||(folder==='projects'&&/\.json$/.test(name))){
        dirty=true
        schedule()
      }
    }))
  await new Promise(ok=>{process.once('SIGINT',ok);process.once('SIGTERM',ok)})
  closing=true
  clearTimeout(timer)
  for(const w of watchers)w.close()
  for(const p of peers)p.end()
  server.close()
}
try{
  const html=await render(start)
  console.log(pathToFileURL(resolve(out,'index.html')).href)
  if(live)await follow(html)
}finally{await (await browserPromise).close()}

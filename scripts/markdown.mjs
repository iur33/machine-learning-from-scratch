/**
 * A portable version for GitHub and ordinary Markdown readers. Keep literal
 * TeX and real Python sources. Render one deterministic state of each Vue
 * diagram with a clean offline browser, with no personal local storage.
 */
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {posix,dirname} from 'node:path'
import {webkit} from 'playwright-core'
import {zipSync,unzipSync,strToU8} from 'fflate'
import {readChapter} from './chapters.mjs'
import {catalog,guidePages,index} from '../src/catalog.js'
import {exercises} from '../src/exercises.js'
const pages=[...guidePages,...catalog],read=f=>readFileSync(f,'utf8')
const records=JSON.parse(read('.generated/chapters.json'))
const quiz=JSON.parse(read('.generated/quiz.json'))
const name=k=>'chapters/'+(index[k].no==='00'?'':index[k].no+'-')+k+'.md'
const zip={}
function put(path,value){
  assert(!Object.hasOwn(zip,path)&&!path.startsWith('/')&&!path.includes('..'))
  const data=typeof value==='string'?strToU8(value):value
  zip[path]=data
  const out='dist/markdown/'+path
  mkdirSync(dirname(out),{recursive:true})
  writeFileSync(out,data)
}
const internal=(id,section,sub)=>{
  if(section==='ide')section='exercise-'+(sub||exercises[id][0].id)
  return posix.basename(name(id))+(section?'#'+section:'')
}
const linkFor=(id,prefix='')=>'['+(index[id].no==='00'?'':index[id].no+'　')+index[id].short+']('+prefix+posix.basename(name(id))+')'
const code=(lang,body)=>'```'+lang+'\n'+body.trimEnd()+'\n```'
const details=(title,body)=>'<details>\n<summary>'+title+'</summary>\n\n'+body+'\n\n</details>'
const anchor=id=>'<a name="'+id+'"></a>\n\n'
function questions(id){
  return '### 合上笔记，试着回答\n\n'+quiz[id].map(([q,answers,key,explain],i)=>
    '**'+(i+1)+'. '+q+'**\n\n'+answers.map((a,j)=>'- '+('ABC'[j])+'. '+a).join('\n')+'\n\n'+
    details('核对答案与理由','**'+('ABC'[key])+'**　'+explain)).join('\n\n')
}
function workshop(id){
  if(!exercises[id])return '参见[配套练习说明](../practice/README.md)。'
  let body='### 从一组数写到一个模块\n\n输入框里的 JSON 外层是参数列表。可在单文件 HTML 的编程练习里运行和判题，也可在 Python 里用 `solve(*args)` 验算。先独立实现，遇到困难再看提示。\n\n'
  body+=exercises[id].map(t=>{
    const [key,args,expected,why]=t.cases[0]
    const demo='输入　`'+JSON.stringify(args)+'`\n\n输出　`'+JSON.stringify(expected)+'`\n\n'+why
    return anchor('exercise-'+t.id)+'#### '+t.label+'\n\n'+t.goal+'\n\n'+t.inputs.map(x=>'- '+x).join('\n')+'\n\n'+t.output+
      '\n\n'+code('python',t.starter)+'\n\n**'+key+'**\n\n'+demo+
      '\n\n'+details('逐步提示',t.hints.map((v,i)=>(i+1)+'. '+v).join('\n'))+
      '\n\n'+details('核对参考实现',code('python',t.ref))+
      '\n\n'+details('查看本题 '+t.cases.length+' 组测试',t.cases.map(([title,x,y,s])=>'**'+title+'**\n\n'+
      code('json',JSON.stringify({input:x,expected:y}))+'\n\n'+(s||'')).join('\n\n'))
  }).join('\n\n')
  return body+'\n\n**完整手写任务**　补全 [labs/unit/'+id+'.py](../practice/labs/unit/'+id+'.py)，从 `practice/` 目录运行 `python -m labs.check '+id+'`。参见[练习包说明](../practice/README.md)。'
}
let toc='# 从零手写深度学习与大模型后训练\n\n**Markdown 阅读版 · 审阅稿**　'+
  '从 [6.2 LoRA]('+name('lora')+') 或 [4.1 自注意力]('+name('attention')+') 开始。先写出第一步的形状和梯度，再看参考实现。\n\n'+
  '正文、公式、图、代码、练习与测试随包提供。交互图在这里展示初始状态，文中的滑动、切换、导出和即时判题操作可在配套单文件 HTML 里使用。请使用支持数学公式的 Markdown 阅读器，或在 GitHub 上浏览。遵循[练习说明](practice/README.md)在自己的环境中做张量练习。\n\n'+
  guidePages.map(t=>linkFor(t.id,'chapters/')).join(' · ')+' · [全部来源](SOURCES.md)\n'
let group=''
for(const {id,group:g,no} of catalog){
  if(g!==group){group=g;toc+='\n## 第 '+no[0]+' 章　'+g+'\n\n'}
  toc+='- ['+no+'　'+records[id].title+']('+name(id)+')\n'
}
toc+='\n## 复核与说明\n\n[验证范围](VERIFICATION.md) · [资料与许可](THIRD_PARTY_NOTICES.md) · [署名和改编](COPYING.md)\n\n需要网页交互或重新构建时，请使用配套 HTML 或完整源码包。当前为 AI 辅助编写的审阅稿。\n'
put('README.md',toc)
for(const path of ['COPYING.md','LICENSE','LICENSE-DOCS'])put(path,readFileSync(path))
put('THIRD_PARTY_NOTICES.md',read('THIRD_PARTY_NOTICES.md').replace('](projects/','](practice/projects/'))
put('VERIFICATION.md','> 这是随书完整源码的验证记录。这里的模块和项目均在 `practice/` 内。构建脚本和浏览器测试请使用源码包。\n\n'+
   read('VERIFICATION.md').replace(/\]\(docs\/chapters\/([a-z]+)\.md\)/g,(_,id)=>']('+name(id)+')').replace(/\]\((labs|projects)\//g,(_,dir)=>'](practice/'+dir+'/'))
put('SOURCES.md',read('SOURCES.md').replace(/\]\((docs\/(?:chapters|guide)\/[^)]+)\)/g,(_,file)=>']('+name(pages.find(c=>c.file===file).id)+')'))
for(const [rel,data] of Object.entries(unzipSync(readFileSync('dist/pytorch-labs.zip'))))put('practice/'+rel,data)
const browser=await webkit.launch()
const page=await browser.newPage({offline:true,locale:'zh-CN',viewport:{width:1360,height:1450},deviceScaleFactor:1.6})
const errors=[]
page.on('pageerror',e=>errors.push(e.message))
page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected request')})
let total=0
try{
  await page.goto(new URL('../dist/深度学习与大模型后训练.html',import.meta.url).href)
  await page.addStyleTag({content:'.top,.to-top,.notice{visibility:hidden} *{transition:none!important;animation:none!important}'})
  for(const {id,file,no} of pages){
    let body=readChapter(file).trim()
    const info=records[id],i=catalog.findIndex(t=>t.id===id)
    const top='[目录](../README.md)'+(i>0?'　·　上一节 '+linkFor(catalog[i-1].id):'')+(i>=0&&i+1<catalog.length?'　·　下一节 '+linkFor(catalog[i+1].id):'')
    const intro=info.pre.length?'建议先读　'+info.pre.map(k=>linkFor(k)).join('　')+'\n\n':''
    let figs=[]
    if(no!=='00'){
      await page.evaluate(v=>{location.hash=v},id)
      await page.waitForSelector('#'+id+'-sources',{state:'attached'})
      await page.evaluate(async()=>{await document.fonts.ready;await new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f)))})
      const figures=await page.locator('article .lesson-figure').all()
      for(const [idx,f] of figures.entries()){
        const label=(await f.locator('figcaption').first().innerText()).split('\n')[0].trim().replace(/[[\]]/g,'')
        const file='figures/'+id+'-'+(idx+1)+'.png'
        await f.evaluate(el=>el.scrollIntoView({block:'center'}))
        const bytes=await f.screenshot({animations:'disabled'})
        assert(bytes.length>1300,file)
        put(file,bytes);total++
        figs.push('!['+info.no+' '+label+'](../'+file+')')
      }
    }
    body=body.replace(/^# (.+)$/m,(_,title)=>'# '+(no==='00'?'':no+'　')+title+'\n\n'+intro.trimEnd())
      .replace(/^## (.+?) \{#([\w-]+)\}$/gm,(_,h,k)=>anchor(k)+'## '+h)
      .replace(/\]\(#([\w-]+)(?:\/([\w-]+))?(?:\/([\w-]+))?\)/g,(_,dest,k,sub)=>']('+internal(dest,k,sub)+')')
      .replace(/^<!-- code:([\w-]+) -->$/gm,(_,key)=>details('展开 '+key+'.py 的完整参考代码',code('python',read('labs/solutions/'+key+'.py'))))
      .replace(/^<!-- widget:([\w-]+) -->$/gm,(_,w)=>{
        if(w==='questions')return questions(id)
        if(w==='actions')return workshop(id)
        if(w==='map')return '阅读路线见[全书目录](../README.md)。'
        if(w==='references')return '[按章节查看所有参考资料与用途](../SOURCES.md)'
        assert(figs.length,id+' missing '+w)
        return figs.shift()
      })
    assert.equal(figs.length,0,id)
    put(name(id),top+'\n\n'+body+'\n\n---\n\n'+top+'\n')
  }
}finally{await browser.close()}
assert.deepEqual(errors,[])
assert.equal(total,59)
let routes=0
for(const [rel,data] of Object.entries(zip)){
  if(!rel.endsWith('.md'))continue
  const text=new TextDecoder().decode(data)
  assert(!/<!-- (?:widget|code):|^## .+\{#[\w-]+\}$/m.test(text),rel)
  for(const [,path,section] of text.matchAll(/\]\(([^)\s#]+)(?:#([\w-]+))?\)/g)){
    if(path.startsWith('https:'))continue
    const actual=posix.normalize(posix.join(posix.dirname(rel),path))
    assert(Object.hasOwn(zip,actual),rel+' → '+actual)
    if(section)assert(new TextDecoder().decode(zip[actual]).includes(anchor(section).trim()),rel+' #'+section)
    routes++
  }
}
writeFileSync('dist/handbook-markdown.zip',zipSync(Object.fromEntries(Object.entries(zip).map(([k,v])=>['handbook/'+k,v])),{level:6,mtime:new Date(2026,11,31)}))
console.log('Markdown reader:',pages.length,'pages,',total,'illustrations,',routes,'internal links checked.')

/**
 * A portable version for GitHub and ordinary Markdown readers. Keep literal
 * TeX and real Python sources. Render one deterministic state of each Vue
 * diagram with a clean offline browser, with no personal local storage.
 */
import {moduleResult,resultMarkdown} from './expected.mjs'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {posix,dirname} from 'node:path'
import {webkit} from 'playwright-core'
import {zipSync,unzipSync,strToU8} from 'fflate'
import {readChapter,withExampleLinks} from './chapters.mjs'
import {anchor,code,details,questions,workshop} from './reading.mjs'
import {catalog,guidePages,index} from '../src/catalog.js'
import {exercises} from '../src/exercises.js'
const pages=[...guidePages,...catalog],read=f=>readFileSync(f,'utf8')
const records=JSON.parse(read('.generated/chapters.json'))
const figureNotes=JSON.parse(read('scripts/figure-notes.json'))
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
let toc='# 从零学机器学习\n\nMachine Learning from Scratch\n\n**Markdown 阅读版 · 审阅稿**　'+
  '从 [1.1 矩阵、转置与广播]('+name('axes')+') 开始，按目录读到 9.5。先手算，再独立写代码核对。\n\n'+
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
   read('VERIFICATION.md').replace('](README.md#contents)','](README.md)').replaceAll('](CONTRIBUTING.md)','](https://github.com/iur33/machine-learning-from-scratch/blob/main/CONTRIBUTING.md)')
     .replace(/\]\(docs\/chapters\/([a-z]+)\.md\)/g,(_,id)=>']('+name(id)+')').replace(/\]\((labs|projects)\//g,(_,dir)=>'](practice/'+dir+'/'))
put('SOURCES.md',read('SOURCES.md').replace(/\]\((docs\/(?:chapters|guide)\/[^)]+)\)/g,(_,file)=>']('+name(pages.find(c=>c.file===file).id)+')'))
for(const [rel,data] of Object.entries(unzipSync(readFileSync('dist/pytorch-labs.zip'))))put('practice/'+rel,data)
const browser=await webkit.launch()
const errors=[]
async function openReader(width,height,deviceScaleFactor){
  const page=await browser.newPage({offline:true,locale:'zh-CN',viewport:{width,height},deviceScaleFactor})
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected request')})
  await page.goto(new URL('../dist/从零学机器学习.html',import.meta.url).href)
  await page.addStyleTag({content:'.top,.to-top,.notice{visibility:hidden} *{transition:none!important;animation:none!important}'})
  return page
}
async function diagrams(page,id){
  await page.evaluate(v=>{location.hash=v},id)
  await page.waitForSelector('#'+id+'-sources',{state:'attached'})
  await page.evaluate(async()=>{await document.fonts.ready;await new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f)))})
  return page.locator('article .lesson-figure').all()
}
async function capture(figure,file){
  await figure.evaluate(el=>el.scrollIntoView({block:'center'}))
  const bytes=await figure.screenshot({animations:'disabled'})
  assert(bytes.length>1300,file)
  return bytes
}
let total=0
try{
  const page=await openReader(1360,1450,1.6)
  // GitHub at 390 px leaves 324 px for an illustration. Render the responsive
  // controls at that size instead of shrinking a desktop screenshot.
  const compact=await openReader(352,1900,2)
  mkdirSync('dist/compact-figures',{recursive:true})
  for(const {id,file,no} of pages){
    let body=withExampleLinks(id,readChapter(file).trim())
    const info=records[id],i=catalog.findIndex(t=>t.id===id)
    const top='[目录](../README.md)'+(i>0?'　·　上一节 '+linkFor(catalog[i-1].id):'')+(i>=0&&i+1<catalog.length?'　·　下一节 '+linkFor(catalog[i+1].id):'')
    const intro=info.pre.length?'建议先读　'+info.pre.map(k=>linkFor(k)).join('　')+'\n\n':''
    let figs=[]
    if(no!=='00'){
      const figures=await diagrams(page,id)
      const narrow=await diagrams(compact,id)
      assert.equal(narrow.length,figures.length,id)
      for(const [idx,f] of figures.entries()){
        const [label,note]=figureNotes[id+'-'+(idx+1)]
        const file='figures/'+id+'-'+(idx+1)+'.png'
        put(file,await capture(f,file))
        // Only the GitHub chapters need the alternate layout. The portable
        // Markdown archive uses ordinary image links and the HTML is responsive.
        const small=await capture(narrow[idx],file)
        const width=small.readUInt32BE(16)
        assert(width>=600&&width<=660&&small.readUInt32BE(20)>140,file)
        writeFileSync('dist/compact-figures/'+posix.basename(file),small)
        total++
        figs.push('!['+info.no+' '+label+'](../'+file+')\n\n**图 '+info.no+'-'+(idx+1)+'　'+label+'。** '+note)
      }
    }
    body=body.replace(/^# (.+)$/m,(_,title)=>'# '+(no==='00'?'':no+'　')+title+'\n\n'+intro.trimEnd())
      .replace(/^## (.+?) \{#([\w-]+)\}$/gm,(_,h,k)=>anchor(k)+'## '+h)
      .replace(/\]\(#([\w-]+)(?:\/([\w-]+))?(?:\/([\w-]+))?\)/g,(_,dest,k,sub)=>']('+internal(dest,k,sub)+')')
      .replace(/^<!-- code:([\w-]+) -->$/gm,(_,key)=>details('展开 '+key+'.py 的完整参考代码',code('python',read('labs/solutions/'+key+'.py'))+'\n\n'+resultMarkdown(moduleResult(key))))
      .replace(/^<!-- widget:([\w-]+) -->$/gm,(_,w)=>{
        if(w==='questions')return questions(id)
        if(w==='actions')return workshop(id)
        if(w==='map')return '各章节按顺序列在[全书目录](../README.md)。'
        if(w==='references')return '[按章节查看所有参考资料与用途](../SOURCES.md)'
        assert(figs.length,id+' missing '+w)
        return figs.shift()
      })
    assert.equal(figs.length,0,id)
    put(name(id),top+'\n\n'+body+'\n\n---\n\n'+top+'\n')
  }
}finally{await browser.close()}
assert.deepEqual(errors,[])
assert.equal(total,Object.keys(figureNotes).length)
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

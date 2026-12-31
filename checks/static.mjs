import assert from 'node:assert/strict'
import fs from 'node:fs'
import {unzipSync} from 'fflate'
import {catalog,guidePages} from '../src/catalog.js'
import {readChapter,pageRoot} from '../scripts/chapters.mjs'
import {exercises} from '../src/exercises.js'
const read=p=>fs.readFileSync(p,'utf8')
const chapters=JSON.parse(read('.generated/chapters.json'))
const items=Object.values(chapters)
// The HTML reader can execute standalone MicroPython. The Mac app also
// handles torch listings and reference modules. Never mix output with code.
const parts=items.flatMap(c=>[...c.intro,...c.sections.flatMap(s=>s.parts)])
let expected=0,runnable=0,native=0
for(const part of parts){
  if(part.example&&!part.example.torch){runnable++;assert(!part.html)}
  if(part.module||part.example?.torch){native++;assert(part.html?.includes('data-expected'))}
  if(!part.html)continue
  const listings=(part.html.match(/class="listing(?: wrapping)?"/g)||[]).length
  const notes=(part.html.match(/<div class="expected" data-expected>/g)||[]).length
  assert.equal(listings,notes,'Every non-runnable listing needs a result')
  assert.equal(notes,(part.html.match(/<\/code><\/pre><div class="expected"/g)||[]).length)
  expected+=notes
}
assert.deepEqual([runnable,native,expected],[4,52,69])
const file=read('dist/从零学机器学习.html')
assert(file.includes('data:font/woff2;base64,'))
assert(file.includes(fs.readFileSync('vendor/python/micropython.wasm').toString('base64')))
assert(file.includes("connect-src 'none'"))
assert(!/<script\s+src=|<link\s+[^>]*href=["']https?:|file:\/\/\/(?:Users|home)\/|[A-Z]:\\Users\\/i.test(file))
const zipped=fs.readFileSync('dist/pytorch-labs.zip')
assert(file.includes(zipped.toString('base64')))
const downloads='dist/site/downloads/'
const old='dist/深度学习与大模型后训练.html'
if(fs.existsSync(old))assert(read(old)===file,'Existing offline bookmark has stale content')
assert(file.includes('<title>从零学机器学习</title>'))
assert(file.includes('Machine Learning from Scratch')&&read('dist/site/index.html').includes('Machine Learning from Scratch'))
assert(read(downloads+'handbook-offline.html')===file,'Different offline download')
assert(fs.readFileSync(downloads+'pytorch-labs.zip').equals(zipped),'Different lab download')
const offline=unzipSync(fs.readFileSync(downloads+'handbook-offline.zip'))
assert.deepEqual(Object.keys(offline),['从零学机器学习.html'])
assert(Buffer.from(offline['从零学机器学习.html']).equals(Buffer.from(file)),'Different HTML in ZIP')
const entries=unzipSync(zipped)
for (const [name,data] of Object.entries(entries)){
  assert(!name.includes('..')&&!name.startsWith('/'))
  assert.deepEqual(Buffer.from(data),fs.readFileSync(name==='README.md'?'labs/README.md':name))
}
for(const name of ['LICENSE','LICENSE-DOCS','COPYING.md','pyproject.toml']) assert(name in entries,name)
for(const c of [...catalog,...guidePages]){
  const clean=readChapter(c.file)
  assert(!clean.includes('<!-- book:')&&!clean.includes(pageRoot+'#'),c.file+' link in offline text')
}
const ids=Object.values(exercises).flat().map(x=>x.id)
assert.equal(ids.length,new Set(ids).size)
const topics=items.filter(t=>t.no!=='00')
const quizzes=JSON.parse(read('.generated/quiz.json'))
assert.equal(topics.length,48)
assert.equal(items.length,51)
const published=fs.readdirSync('dist/site').filter(n=>n.endsWith('.html')).sort()
assert.deepEqual(published,['404.html', ...items.map(c=>(c.id==='guide'?'index':c.id)+'.html')].sort(),'Unexpected pages in static export')
assert.equal(new Set(topics.map(t=>t.group)).size,9)
assert.equal(ids.length,50)
assert.equal(Object.keys(exercises).length,48)
assert.equal(Object.values(exercises).flat().reduce((s,t)=>s+t.cases.length,0),196)
assert.equal(Object.values(quizzes).flat().length,144)
for(const s of topics){
  const id=s.id, raw=readChapter('docs/chapters/'+id+'.md')
  const parts=[...s.intro,...s.sections.flatMap(x=>x.parts)]
  for(const section of ['practice','sources'])assert(s.sections.some(x=>x.id===section),id+' '+section)
  const notes=s.sections.find(x=>x.id==='sources')
  assert(notes.text.includes('https://')||notes.parts.some(p=>p.html?.includes('href="https://')),id+' no external sources')
  for(const widget of ['actions','questions'])assert.equal(parts.filter(p=>p.widget===widget).length,1,id)
  assert(parts.some(p=>p.widget&&!['actions','questions'].includes(p.widget)),id+' missing figure')
  assert(raw.includes('<!-- code:'+id+' -->')&&raw.includes('$$'),id+' code/formulas')
  assert(exercises[id].length>=1&&exercises[id].every(t=>t.cases.length>=3&&t.hints.length>=2&&t.ref!==t.starter))
  assert.equal(quizzes[id].length,3,id)
  assert(s.pre.every(p=>chapters[p]&&p!==id),id+' prerequisite')
  for(const kind of ['unit','solutions']){
    const path='labs/'+kind+'/'+id+'.py'
    assert(Object.hasOwn(entries,path),path)
    const code=read(path)
    assert.equal(code.includes('raise NotImplementedError'),kind==='unit',path)
  }
}
for(const id of ['connect','stream','tune','preference','rollout']){
  for(const part of ['mini_projects','solutions'])assert(entries['labs/'+part+'/'+id+'.py'],id)
}
for(const id of ['grouped-table','toy-mlp','tiny-reasoner']){
  for(const file of ['README.md','audit.py','train.py'])assert(entries['projects/'+id+'/'+file],id)
}
assert(entries['projects/tiny-reasoner/handbook.ipynb'])
assert(entries['labs/gradients.py'])
assert(file.includes('href="data:image/svg+xml,'))
const refs=new Set()
let routes=0,blocks=0
for(const lesson of items){
  const {id,title,sections}=lesson
  assert(sections.length>=3,id)
  const page=read('dist/site/'+(id==='guide'?'index':id)+'.html')
  assert(page.includes(title.split(' ')[0])&&file.includes(title),title)
  for(const part of sections)assert(page.includes('id="'+id+'-'+part.id+'"'),id+part.id)
  const body=[...lesson.intro,...sections.flatMap(s=>s.parts)].map(p=>p.html||'').join('\n')
  assert(!/katex-error|\$\$|&lt;!-- (?:widget|code):/.test(body),id)
  for(const [,href] of body.matchAll(/<a [^>]*?href="([^"]+)"/g)){
    if(href.startsWith('https:')){
      const u=new URL(href.replaceAll('&amp;','&'))
      assert(!u.username&&!u.password&&u.hostname.includes('.')&&!u.hostname.endsWith('.local'),id+' private link')
      refs.add(u.href); continue
    }
    const [dest,key,task]=href.slice(1).split('/')
    assert(Object.hasOwn(chapters,dest),href)
    if(key==='ide')assert(exercises[dest]?.some(t=>!task||t.id===task),href)
    else if(key)assert(chapters[dest].sections.some(s=>s.id===key),href)
    routes++
  }
  const count=(body.match(/class="equation"/g)||[]).length
  assert.equal((page.match(/class="equation"/g)||[]).length,count,id)
  blocks+=count
}
fs.writeFileSync('.generated/references.txt',[...refs].sort().join('\n')+'\n')
console.log('Static OK:',items.length,'pages,',blocks,'equations,',routes,'internal links,',refs.size,'public source URLs,',ids.length,'exercises,',Object.keys(entries).length,'files in lab ZIP.')

/** Offline regression checks for the tracked GitHub edition. No token or remote renderer required. */
import assert from 'node:assert/strict'
import {readFileSync,readdirSync,lstatSync} from 'node:fs'
import {posix as path} from 'node:path'
import katex from 'katex'
import MarkdownIt from 'markdown-it'
import {catalog,guidePages,index} from '../src/catalog.js'
import {exercises} from '../src/exercises.js'
import {pageRoot,repository,readChapter} from '../scripts/chapters.mjs'
import {syncGitHub} from '../scripts/github.mjs'

syncGitHub()
const read=file=>readFileSync(file,'utf8').replaceAll('\r\n','\n')
const pages=[...catalog,...guidePages]
const stripBlocks=md=>md.replace(/^```[^\n]*\n[\s\S]*?^```[ \t]*$/gm,'')
const root=read('README.md')
const project=JSON.parse(read('package.json'))
assert.equal(repository,'https://github.com/iur33/'+project.name)
assert.equal(pageRoot,'https://iur33.github.io/'+project.name+'/')
assert.equal(project.homepage,pageRoot)
assert.equal(project.repository,'github:iur33/'+project.name)
assert(read('.github/workflows/checks.yml').includes('HANDBOOK_BASE: /'+project.name+'/'))
assert(read('src/Book.vue').includes(repository))
assert(read('pyproject.toml').includes(pageRoot))
const title=root.match(/<img src="docs\/images\/cover\.svg"[^>]+alt="([^"]+)"/)?.[1]
assert.equal(title,'从零学机器学习 · Machine Learning from Scratch','Check the cover title and its alternative text')
const opening=root.split('<a name="contents">')[0]
// README actions are image links. Keep the local artwork, accessible labels and destinations in sync.
const actions=[
  ['read','在线互动阅读版',pageRoot],
  ['practice','手写判题',pageRoot+'#'+catalog[0].id+'/ide'],
  ['offline','下载离线版',pageRoot+'downloads/handbook-offline.zip']
]
const bar=opening.split('</h1>')[1]?.split(/^## /m)[0]??''
const linked=[...bar.matchAll(/<a href="([^"]+)"[^>]*>\s*<img src="docs\/images\/actions\/([\w-]+)\.svg" width="(\d+)%" alt="([^"]+)">\s*<\/a>/g)]
assert.deepEqual(linked.map(([,url,id,,label])=>[id,label,url]),actions,'Check the README links below the cover')
const widths=linked.map(m=>Number(m[3]))
assert(widths.every(w=>w>0)&&widths.reduce((a,b)=>a+b)<=95,'Leave room for spaces between links on small screens')
assert.equal((opening.match(/<img\b|!\[/g)||[]).length,1+actions.length,'Only the cover and the three reader actions belong above the contents')
assert(!/<button\b|shields\.io/i.test(opening),'No embedded controls or external badges in the README')
for(const [id,label] of actions){
  const svg=read('docs/images/actions/'+id+'.svg')
  assert(svg.includes('<title id="title">'+label+'</title>')&&svg.includes('>'+label+'</text>'),id+' label')
  assert(!/<(?:script|foreignObject|image)\b|\b(?:on\w+|href)\s*=|@import|url\(/i.test(svg),id+' must stand alone')
}
for(const name of ['handbook-offline.zip','pytorch-labs.zip']){
  assert(root.includes(']('+pageRoot+'downloads/'+name+')'),'Missing current download '+name)
}
for(const name of ['cover','cover-compact']){
  const file='docs/images/'+name+'.svg'
  const svg=read(file)
  assert(root.includes('"'+file+'"')&&svg.includes('<title id="title">'+title+'</title>'),file)
  for(const label of title.split(' · '))assert(svg.includes('>'+label+'</text>'),file+' visible title '+label)
  assert(!/<script|<foreignObject|\b(?:on\w+|href)=/i.test(svg),file+' must stand alone')
}
const contents=[...root.matchAll(/^\| \[(\d+\.\d+)　[^\]]+\]\((docs\/chapters\/[\w-]+\.md)\) \| .+? \| \[[^\]]+\]\(([^)]+)\) \|$/gm)]
assert.deepEqual(contents.map(m=>m.slice(1)),catalog.map(c=>[c.no,c.file,pageRoot+'#'+c.id+'/ide']),'Missing, duplicated or out-of-order README entry')
const groups=[...new Set(catalog.map(c=>c.group))]
assert.equal(groups.length,9)
assert.deepEqual([...root.matchAll(/^### 第 (\d+) 章　(.+)$/gm)].map(m=>m.slice(1)),groups.map((title,i)=>[String(i+1),title]))
assert.equal(catalog.length,48)
const guideMap=read(index.guide.file).split('<!-- book:widget:map -->')[1].split('<!-- /book -->')[0]
assert.deepEqual([...guideMap.matchAll(/\]\(\.\.\/chapters\/([\w-]+)\.md\)/g)].map(m=>m[1]),catalog.map(c=>c.id),'Guide order')
for(const [i,c] of catalog.entries()){
  const seen=new Set(catalog.slice(0,i).map(t=>t.id))
  assert(c.pre.every(id=>seen.has(id)),c.id+' has a prerequisite later in the book')
}
for(const dir of ['chapters','guide']){
  const files=readdirSync('docs/'+dir).filter(f=>f.endsWith('.md')).map(f=>'docs/'+dir+'/'+f)
  assert.deepEqual(files.sort(),pages.map(c=>c.file).filter(file=>file.startsWith('docs/'+dir+'/')).sort())
}
const files=['README.md','CONTRIBUTING.md','SOURCES.md','VERIFICATION.md','ERRATA.md','COPYING.md',
  'THIRD_PARTY_NOTICES.md','labs/README.md',...['grouped-table','toy-mlp','tiny-reasoner'].map(n=>'projects/'+n+'/README.md'),
  ...pages.map(c=>c.file)]
const anchors=new Map(), sections=new Map()
for(const file of files){
  const html=stripBlocks(read(file))
  const ids=[...html.matchAll(/^<a name="([\w-]+)"><\/a>$/gm)].map(m=>m[1])
  assert.equal(new Set(ids).size,ids.length,file+' duplicate anchors')
  anchors.set(file,new Set(ids))
}
for(const c of pages){
  sections.set(c.id,new Set([...readChapter(c.file).matchAll(/^## .+ \{#([\w-]+)\}$/gm)].map(m=>m[1])))
}
let links=0,interactive=0,inline=0,display=0,python=0,answers=0,tests=0
const illustrations=new Set()
const markdown=new MarkdownIt({html:true})
for(const file of files){
  const html=markdown.render(read(file))
  for(const [,url] of html.matchAll(/<(?:a|img|source)\b[^>]*?\s(?:href|src|srcset)="([^"]+)"/g)){
    const context=file+' → '+url
    if(url.startsWith(pageRoot+'#')){
      const [id,key,task,...extra]=url.slice(pageRoot.length+1).split('/')
      assert(Object.hasOwn(index,id)&&!extra.length,context)
      if(key==='ide')assert(exercises[id]?.some(t=>!task||task===t.id),context)
      else if(task==='example'||task==='tensor'){
        const section=readChapter(index[id].file).split(/^## /m).find(t=>t.split('\n')[0].endsWith('{#'+key+'}'))
        const marker=task==='tensor'?/^<!-- run-torch -->\n```python\n/m:/^<!-- run-python(?::.*?)? -->\n```python\n/m
        assert(section&&marker.test(section),context)
      }else assert(!task&&(!key||sections.get(id).has(key)),context)
      interactive++
      continue
    }
    if(url.startsWith('https://'))continue
    const [target,hash]=url.split('#')
    const dest=target?path.join(path.dirname(file),target):file
    assert(!path.isAbsolute(target)&&!dest.startsWith('..')&&lstatSync(dest).isFile(),context)
    if(hash)assert(anchors.get(dest)?.has(hash),context)
    links++
  }
}
for(const c of pages){
  const {id,file,no}=c
  const md=read(file)
  const source=readChapter(file)
  const examples=(source.match(/^```(?:python|bash)$/gm)||[]).length
  const refs=(source.match(/^<!-- code:[\w-]+ -->$/gm)||[]).length
  assert.equal((md.match(/^\*\*预期输出(?: · [^\n*]+)?\*\*$/gm)||[]).length,examples+refs,file+' missing expected result')
  const t=stripBlocks(md)
  assert(!/<!-- (?:widget|code):|^## .+ \{#[\w-]+\}|\$\$/m.test(t),file+' unconverted notation')
  const formulas=[...md.matchAll(/^```math\n([\s\S]*?)\n```$/gm)]
  const spans=[...t.matchAll(/\$`([^`\n]+)`\$/g)]
  for(const [rows,block] of [[formulas,true],[spans,false]]){
    for(const [,tex] of rows){
      assert(tex.trim()&&!/\\\\\n/.test(tex),file+' Markdown line ending in '+tex)
      assert(!/[<>]|\\operatorname\b/.test(tex),file+' expression unsupported by the GitHub browser renderer')
      if(!block)assert(!tex.includes('&'),file+' double-escaped math entity')
      katex.renderToString(tex,{displayMode:block,trust:false,throwOnError:true,strict:'error'})
    }
  }
  inline+=spans.length
  display+=formulas.length
  python+=(md.match(/^```python$/gm)||[]).length
  const outline=md.match(/<summary>本[节页]目录<\/summary>([\s\S]*?)<\/details>/)
  assert(outline,file+' missing section navigation')
  assert.deepEqual([...outline[1].matchAll(/\]\(#([\w-]+)\)/g)].map(m=>m[1]),[...sections.get(id)],file+' outline')
  if(no==='00')continue
  assert(anchors.get(file).has('exercises')&&t.includes('[手写练习](#exercises)'),file+' missing in-chapter worksheets')
  const count=exercises[id].length
  assert(md.startsWith('# '+no+'　')&&formulas.length&&spans.length,file+' title or formulas')
  const figures=[...t.matchAll(/^<picture>\n([\s\S]+?)\n<\/picture>$/gm)]
  assert(figures.length>0,file+' no illustration')
  for(const [i,[,picture]] of figures.entries()){
    const compact=picture.match(/<source media="\(max-width: 640px\)" srcset="\.\.\/images\/compact\/([\w-]+)\.png">/)
    const fallback=picture.match(/<img src="\.\.\/images\/figures\/([\w-]+)\.png" width="100%" alt="图 ([^"]+)">/)
    assert(compact&&fallback,file+' missing compact or wide illustration')
    const [,name,label]=fallback
    assert.equal(compact[1],name,file+' compact and wide images must be the same example')
    assert.equal(name,id+'-'+(i+1))
    assert(label.startsWith(no+'-'+(i+1)+'　')&&t.includes('**图 '+label+'。** '),name)
    illustrations.add(name)
  }
  const modules=[...readChapter(file).matchAll(/^<!-- code:([\w-]+) -->$/gm)].map(m=>m[1])
  assert(modules.includes(id),file)
  for(const key of modules){
    assert(md.includes('```python\n'+read('labs/solutions/'+key+'.py').trimEnd()+'\n```'),file+' '+key+'.py')
  }
  assert.equal((md.match(/^<summary>核对答案与理由<\/summary>/gm)||[]).length,3,file)
  assert.equal((md.match(/^<details>/gm)||[]).length,4+3*count,file)
  assert.equal((md.match(/^<\/details>/gm)||[]).length,4+3*count,file)
  assert(t.includes('(' +pageRoot+'#'+id+'/ide)')&&t.includes('../../labs/unit/'+id+'.py'),file)
  for(const task of exercises[id]){
    assert(anchors.get(file).has('exercise-'+task.id)&&t.includes('('+pageRoot+'#'+id+'/ide/'+task.id+')'),file)
    for(const body of [task.starter,task.ref])assert(md.includes('```python\n'+body.trimEnd()+'\n```'),task.id)
    for(const [,input,expected] of task.cases){
      assert(md.includes('```json\n'+JSON.stringify({input,expected})+'\n```'),task.id)
      tests++
    }
    answers++
  }
}
assert.equal(illustrations.size,Object.keys(JSON.parse(read('scripts/figure-notes.json'))).length)
assert.equal(answers,50)
assert.equal(tests,196)
console.log('GitHub OK:',links,'local links,',interactive,'interactive links,',inline,'inline formulas,',
  display,'display formulas,',python,'Python blocks,',illustrations.size,'illustrations,',answers,'exercises,',tests,'examples.')

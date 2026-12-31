/** Synchronize tracked GitHub pages without keeping a second manuscript.
 *  Update only the bounded regions, stable anchors, title numbers and math delimiters. */
import {moduleResult,resultMarkdown} from './expected.mjs'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync,readdirSync,lstatSync,copyFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {catalog,guidePages,index} from '../src/catalog.js'
import {readChapter,chapterText,pageRoot,repository,relative,toGitHubLinks,toGitHubMath,withExampleLinks} from './chapters.mjs'
import {code,anchor,details,questions,workshop} from './reading.mjs'

const read=f=>readFileSync(f,'utf8').replace(/\r\n/g,'\n')
const notes=JSON.parse(read('scripts/figure-notes.json'))
const figureDir='docs/images/figures'
const compactDir='docs/images/compact'
const pages=[...guidePages,...catalog]
const chapters=Object.fromEntries(catalog.map(c=>[c.no[0],c.group]))
const link=(file,id,label)=>'['+(label||((index[id].no==='00'?'':index[id].no+' ')+index[id].short))+']('+relative(file,index[id].file)+')'
const region=(kind,content)=>'<!-- book:'+kind+' -->\n'+content+'\n<!-- /book -->'
const home='[全书目录](../../README.md#contents)'

function outline(c,plain){
  const items=[...plain.matchAll(/^## (.+?) \{#([\w-]+)\}$/gm)]
  assert(items.length>=3,c.file+' needs section anchors')
  return details((c.no==='00'?'本页':'本节')+'目录',items.map(([,title,key],i)=>
    '- ['+String(i+1).padStart(2,'0')+'　'+title.replace(/^\d{2}　/,'')+'](#'+key+')').join('\n'))
}
function toolbar(c){
  if(c.no==='00')return [home,'[从第一节开始](../chapters/axes.md)','[打开互动版]('+pageRoot+'#'+c.id+')','[练习包说明](../../labs/README.md)'].join('　·　')
  const links=[home,'[第 '+c.no[0]+' 章　'+c.group+'](../../README.md#chapter-'+c.no[0]+')',
    '[代码](#code-'+c.id+')','[手写练习](#exercises)','[互动版（可操作图示）]('+pageRoot+'#'+c.id+')','[网页判题]('+pageRoot+'#'+c.id+'/ide)']
  return links.join('　·　')+(c.pre.length?'\n\n建议先读　'+c.pre.map(id=>link(c.file,id)).join('　·　'):'')
}
function footer(c){
  const i=catalog.indexOf(c)
  const links=[]
  if(i>=0){
    const prev=i?catalog[i-1]:index.guide
    const next=catalog[i+1]
    links.push('← 上一节 '+link(c.file,prev.id),home)
    links.push(next?'下一节 '+link(c.file,next.id)+' →':'[继续做五个联调项目](../../labs/README.md) →')
  }else{
    links.push(home,...guidePages.filter(t=>t!==c).map(t=>link(c.file,t.id)),link(c.file,catalog[0].id)+' →')
    links.push('[下载离线版]('+pageRoot+'downloads/handbook-offline.zip)',
      '[提交反馈]('+repository+'/issues/new?template=reading.yml)')
  }
  return '---\n\n'+links.join('　·　')
}
function mapPage(file){
  return Object.entries(chapters).map(([n,title])=>{
    const lessons=catalog.filter(c=>c.group===title).map(c=>link(file,c.id))
    return '**第 '+n+' 章　'+title+'**　'+lessons.join(' · ')
  }).join('\n\n')
}
function inlineCode(name){
  const filename='labs/solutions/'+name+'.py'
  return anchor('code-'+name)+'[查看源文件 `'+name+'.py`](../../'+filename+')\n\n'+code('python',read(filename))+'\n\n'+resultMarkdown(moduleResult(name))
}
function illustration(c,num,section){
  const name=c.id+'-'+num
  const [label,note]=notes[name]||[]
  assert(label&&note,c.file+' missing figure note for '+name)
  const image=relative(c.file,figureDir+'/'+name+'.png')
  const compact=relative(c.file,compactDir+'/'+name+'.png')
  const alt='图 '+c.no+'-'+num+'　'+label
  assert(!/[<>&"]/.test(alt),name+' invalid illustration label')
  const where=pageRoot+'#'+c.id+(section?'/'+section:'')
  return '<picture>\n'+
    '  <source media="(max-width: 640px)" srcset="'+compact+'">\n'+
    '  <img src="'+image+'" width="100%" alt="'+alt+'">\n'+
    '</picture>\n\n'+
    '**图 '+c.no+'-'+num+'　'+label+'。** '+note+' [打开交互图]('+where+')'
}
export function githubChapter(c,plain=readChapter(c.file)){
  let fig=0,section=''
  const text=toGitHubMath(toGitHubLinks(c.file,withExampleLinks(c.id,plain.trim())))
    .replace(/^# (.+)$/m,(_,title)=>'# '+(c.no==='00'?'':c.no+'　')+title+'\n\n'+region('header',toolbar(c)+'\n\n'+outline(c,plain)))
    .replace(/^## (.+?) \{#([\w-]+)\}$|^<!-- (code|widget):([\w-]+) -->$/gm,(_,h,key,type,name)=>{
      if(h){section=key;return anchor(key)+'## '+h}
      let body
      if(type==='code')body=inlineCode(name)
      else if(name==='questions')body=questions(c.id)
      else if(name==='actions')body=workshop(c.id,{github:true})
      else if(name==='map')body=mapPage(c.file)
      else if(name==='references')body='[按节查看论文、教材、框架文档及采用的内容](../../SOURCES.md)'
      else body=illustration(c,++fig,section)
      return region(type+':'+name,body)
    })+'\n\n'+region('footer',footer(c))+'\n'
  assert.equal(chapterText(c.file,text),plain,c.file+' changed when converted back to interactive text')
  return text
}
function syncFigures(copy,dir,from){
  const names=Object.keys(notes).map(n=>n+'.png').sort()
  assert.equal(names.length,60)
  if(copy){
    assert.deepEqual(readdirSync(from).filter(f=>f.endsWith('.png')).sort(),names)
    mkdirSync(dir,{recursive:true})
    for(const name of names)copyFileSync(from+'/'+name,dir+'/'+name)
  }
  assert.deepEqual(readdirSync(dir).filter(f=>f!=='.DS_Store').sort(),names)
  for(const name of names){
    assert(/^[a-z]+-\d+\.png$/.test(name))
    const file=dir+'/'+name
    assert(lstatSync(file).isFile(),file)
    const bytes=readFileSync(file)
    assert.equal(bytes.subarray(0,8).toString('hex'),'89504e470d0a1a0a',file)
    const w=bytes.readUInt32BE(16)
    assert(dir===compactDir?w>=600&&w<=660:w>=840,file)
    assert(bytes.readUInt32BE(20)>140,file)
  }
}
export function syncGitHub({write=false,figures=false}={}){
  const rendered=pages.map(c=>[c.file,githubChapter(c)])
  syncFigures(figures,figureDir,'dist/markdown/figures')
  syncFigures(figures,compactDir,'dist/compact-figures')
  let updates=0
  for(const [file,text] of rendered){
    if(text===read(file))continue
    assert(write,file+' is out of sync. Run pnpm run book:sync')
    writeFileSync(file,text);updates++
  }
  console.log('GitHub book:',Object.keys(chapters).length,'chapters,',catalog.length,'lessons,',guidePages.length,'guides,',Object.keys(notes).length,'figures,',updates,'files updated.')
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  syncGitHub({write:process.argv.includes('--write'),figures:process.argv.includes('--figures')})

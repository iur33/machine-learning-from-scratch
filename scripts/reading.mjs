/** Shared, readable equivalents of quiz and IDE widgets for both Markdown editions. */
import {readFileSync} from 'node:fs'
import {exercises} from '../src/exercises.js'
import {pageRoot} from './chapters.mjs'

export const code=(lang,body)=>'```'+lang+'\n'+body.trimEnd()+'\n```'
export const details=(title,body)=>'<details>\n<summary>'+title+'</summary>\n\n'+body+'\n\n</details>'
export const anchor=id=>'<a name="'+id+'"></a>\n\n'

export function questions(id){
  const rows=JSON.parse(readFileSync('docs/checks/'+id+'.json','utf8'))
  return '### 合上笔记，试着回答\n\n'+rows.map(([q,answers,key,explain],i)=>
    '**'+(i+1)+'. '+q+'**\n\n'+answers.map((a,j)=>'- '+('ABC'[j])+'. '+a).join('\n')+'\n\n'+
    details('核对答案与理由','**'+('ABC'[key])+'**　'+explain)).join('\n\n')
}
export function workshop(id,{github=false}={}){
  const labs=github?'../../labs/':'../practice/labs/'
  const guide=github?'../../labs/README.md':'../practice/README.md'
  if(!exercises[id])return '参见[配套练习说明]('+guide+')。'
  let body=anchor('exercises')+'### 从一组数写到一个模块\n\n'
  body+='每道题把输入写成 JSON 数组，每一项对应 `solve` 的一个参数。先独立实现，再用样例核对输出。'
  body+=github?'可以在网页判题，也可以在本地调用 `solve(*args)`。':'可以在单文件 HTML 的编程练习里运行，也可以在 Python 里调用 `solve(*args)`。'
  body+='\n\n'+exercises[id].map(t=>{
    const [key,args,expected,why]=t.cases[0]
    const demo='输入　`'+JSON.stringify(args)+'`\n\n输出　`'+JSON.stringify(expected)+'`'+(why?'\n\n'+why:'')
    const run=github?'[打开本题，运行或提交代码]('+pageRoot+'#'+id+'/ide/'+t.id+')\n\n':''
    return anchor('exercise-'+t.id)+'#### '+t.label+'\n\n'+t.goal+'\n\n'+t.inputs.map(x=>'- '+x).join('\n')+'\n\n'+t.output+
      '\n\n'+code('python',t.starter)+'\n\n'+run+'**'+key+'**\n\n'+demo+
      '\n\n'+details('逐步提示',t.hints.map((v,i)=>(i+1)+'. '+v).join('\n'))+
      '\n\n'+details('查看本题 '+t.cases.length+' 组测试',t.cases.map(([title,x,y,s])=>'**'+title+'**\n\n'+
      code('json',JSON.stringify({input:x,expected:y}))+ (s?'\n\n'+s:'')).join('\n\n'))+
      '\n\n'+details('核对参考实现',code('python',t.ref))
  }).join('\n\n')
  return body+'\n\n**完整手写任务**　补全 [labs/unit/'+id+'.py]('+labs+'unit/'+id+'.py)，从 '+
    (github?'仓库或练习包根目录':'`practice/` 目录')+'运行 `python -m labs.check '+id+'`。参见[练习包说明]('+guide+')。'
}

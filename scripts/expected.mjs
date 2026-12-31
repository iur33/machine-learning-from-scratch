// One set of results for the web reader, GitHub and portable Markdown.
// Count source listings within a section, before inserting lab modules and exercises.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const {examples,modules}=JSON.parse(readFileSync(new URL('./expected.json',import.meta.url),'utf8'))

export function exampleResult(id,section,ordinal){
  const key=id+'/'+section+(ordinal===1?'':'/'+ordinal)
  const item=examples[key]
  assert(item&&(item.output||item.note),'Missing expected output for '+key)
  return {label:'预期输出',...item}
}
export function moduleResult(name){
  assert(modules[name],'Missing return example for '+name)
  return {label:'预期输出 · 仅定义，不打印',note:modules[name]}
}
export function resultMarkdown({label,output,note}){
  // Keep literal output in a separate fence, out of the copyable program.
  return ['**'+label+'**',output&&'```text\n'+output+'\n```',note].filter(Boolean).join('\n\n')
}
export function withResults(id,body){
  let section,ordinal=0
  return body.replace(/^## .+? \{#([\w-]+)\}$|^```(?:python|bash)\n[\s\S]*?^```[ \t]*$/gm,(block,key)=>{
    if(key){section=key;ordinal=0;return block}
    const text=resultMarkdown(exampleResult(id,section,++ordinal))
    return block+'\n\n<!-- book:result -->\n'+text+'\n<!-- /book -->'
  })
}

/** The tracked chapters double as the GitHub book. The interactive reader
 *  replaces generated regions with live components and uses local routes. */
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {withResults} from './expected.mjs'
import {posix} from 'node:path'
import {catalog,guidePages,index} from '../src/catalog.js'

export const pageRoot='https://iur33.github.io/machine-learning-from-scratch/'
export const repository='https://github.com/iur33/machine-learning-from-scratch'
const byFile=new Map([...catalog,...guidePages].map(c=>[c.file,c]))
export function relative(from,to){
  return posix.relative(posix.dirname(from),to)
}
export function toGitHubLinks(file,text){
  return text.replace(/\]\(#([\w-]+)(?:\/([\w-]+))?(?:\/([\w-]+))?\)/g,(_,id,section,task)=>{
    assert(index[id],file+' unknown destination '+id)
    const anchor=section==='ide'?(task?'exercise-'+task:'exercises'):section
    return ']('+relative(file,index[id].file)+(anchor?'#'+anchor:'')+')'
  })
}
function toLocalLinks(file,text){
  return text.replace(/\]\(([^)\s#]+\.md)(?:#([\w-]+))?\)/g,(whole,path,key)=>{
    if(path.startsWith('https://'))return whole
    const other=byFile.get(posix.join(posix.dirname(file),path))
    assert(other,file+' not a chapter: '+path)
    const section=key==='exercises'?'ide':key?.replace(/^exercise-/,'ide/')
    return '](#'+other.id+(section?'/'+section:'')+')'
  })
}
// GitHub's backtick-delimited math form survives punctuation, subscripts,
// and Markdown formatting. Never rewrite Python, shell or literal dollars.
// The GitHub browser renderer rejects \operatorname and treats a literal
// "<j" as markup even inside a math fence. Keep these substitutions
// reversible so a GitHub edit and a site rebuild share the same math.
function githubTex(tex){
  return tex.replaceAll('<','\\lt{}').replaceAll('>','\\gt{}')
    .replace(/\\operatorname\{([A-Za-z0-9@]+)\}/g,'{\\mathrm{$1}}')
}
function localTex(tex){
  return tex.replaceAll('\\lt{}','<').replaceAll('\\gt{}','>')
    .replace(/\{\\mathrm\{([A-Za-z0-9@]+)\}\}/g,'\\operatorname{$1}')
}
function githubInline(tex){
  // Inline code spans double-escape HTML entities on GitHub. Spell out
  // comparisons in TeX. For a 2 × 2 inline matrix, put the same columns
  // side by side inside a single pair of brackets. Blocks keep their '&'.
  const clean=githubTex(tex)
    .replace(/\\begin\{bmatrix\}(-?\d+)&(-?\d+)\\\\(-?\d+)&(-?\d+)\\end\{bmatrix\}/g,
      (_,a,b,c,d)=>'\\left[\\begin{matrix}'+a+'\\\\'+c+'\\end{matrix}\\quad\\begin{matrix}'+b+'\\\\'+d+'\\end{matrix}\\right]')
  assert(!clean.includes('&'),'Use a display block for an aligned expression: '+tex)
  return clean
}
function localInline(tex){
  return localTex(tex)
    .replace(/\\left\[\\begin\{matrix\}(-?\d+)\\\\(-?\d+)\\end\{matrix\}\\quad\\begin\{matrix\}(-?\d+)\\\\(-?\d+)\\end\{matrix\}\\right\]/g,
      (_,a,c,b,d)=>'\\begin{bmatrix}'+a+'&'+b+'\\\\'+c+'&'+d+'\\end{bmatrix}')
}
export function toGitHubMath(text){
  return text.replace(/^```[^\n]*\n[\s\S]*?^```[ \t]*$|^\$\$\n[\s\S]*?^\$\$[ \t]*$|`[^`\n]+`|\$([^$\n]+)\$/gm,
    (whole,tex)=>{
      if(tex!==undefined)return '$`'+githubInline(tex)+'`$'
      if(!whole.startsWith('$$\n'))return whole
      // Fences protect matrix rows and TeX punctuation from GFM escapes.
      // Explicit zero extra line spacing avoids a trailing backslash at EOL.
      const body=githubTex(whole.trimEnd().slice(3,-3)).replaceAll('\\\\\n','\\\\[0pt]\n')
      return '```math\n'+body+'\n```'
    })
}
// Static readers keep the exact source, with a link to the corresponding live block.
export function torchNotebook(id,section){
  return 'https://colab.research.google.com/github/iur33/machine-learning-from-scratch/blob/main/docs/notebooks/'+id+'.ipynb#scrollTo='+id+'-'+section
}
export function withExampleLinks(id,body){
  let section
  const seen=new Set()
  return withResults(id,body).replace(/^## .+? \{#([\w-]+)\}$|^<!-- run-(python(?::.*?)?|torch) -->$/gm,(line,key,kind)=>{
    if(key){section=key;return line}
    const torch=kind==='torch'
    const url=pageRoot+'#'+id+'/'+section+(torch?'/tensor':'/example')
    assert(section&&!seen.has(url),id+' needs a unique section link for each example of this kind')
    seen.add(url)
    if(torch)return line+'\n[在互动版查看代码]('+url+') · [在 Colab 运行原例]('+torchNotebook(id,section)+')\n'
    return line+'\n[在互动版运行本例]('+url+')\n'
  })
}
export function chapterText(file,source){
  const c=byFile.get(file)
  assert(c,'Unknown chapter '+file)
  let raw=source.replace(/\r\n/g,'\n')
  raw=raw.replace(/^<!-- book:header -->\n[\s\S]*?^<!-- \/book -->\n\n/m,'')
    .replace(/\n\n<!-- book:footer -->\n[\s\S]*?<!-- \/book -->\s*$/,'\n')
    .replace(/\n\n<!-- book:result -->\n[\s\S]*?^<!-- \/book -->$/gm,'')
    .replace(/^<!-- book:(code|widget):([\w-]+) -->\n[\s\S]*?^<!-- \/book -->$/gm,
      (_,kind,key)=>'<!-- '+kind+':'+key+' -->')
  assert(!/<!-- (?:book:|\/book)/.test(raw),file+' malformed generated region')
  raw=raw.replace(/^(<!-- run-python(?::.*?)? -->)\n\[在互动版运行本例\]\(https:\/\/[^\n]+\)\n\n/gm,'$1\n')
  raw=raw.replace(/^(<!-- run-torch -->)\n\[在互动版查看代码\]\(https:\/\/[^)\n]+\) · \[在 Colab 运行原例\]\(https:\/\/[^)\n]+\)\n\n/gm,'$1\n')
  const prefix='# '+c.no+'　'
  if(c.no!=='00'&&raw.startsWith(prefix))raw='# '+raw.slice(prefix.length)
  raw=raw.replace(/^```math\n([\s\S]*?)\n```$/gm,
      (_,tex)=>'$$\n'+localTex(tex).replaceAll('\\\\[0pt]\n','\\\\\n')+'\n$$')
    .replace(/^<a name="([\w-]+)"><\/a>\n\n## (.+)$/gm,(_,id,title)=>'## '+title+' {#'+id+'}')
    .replace(/\$`([^`\n]+)`\$/g,(_,tex)=>'$'+localInline(tex)+'$')
  return toLocalLinks(file,raw)
}
export function readChapter(file){
  return chapterText(file,readFileSync(file,'utf8'))
}

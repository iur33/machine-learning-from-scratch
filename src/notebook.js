import {topics} from './chapters'
import {reactive, watch, ref} from 'vue'
import {exerciseZip} from '../.generated/package.js'
import {exercises} from './exercises'
const storageKey='dl-handbook:v1'
const oldKey='dl-handbook:sample-1'
export const ids=Object.values(exercises).flat().map(t=>t.id)
const lessonIds=topics.map(c=>c.id)
export const book=reactive({last:topics[0].id,theme:'light',started:false,verified:{},done:{},checks:{},drafts:{},inputs:{},quiz:{},scale:1})
export const unavailable=ref(false)
export const note=ref('')
let clearId
export function tell(t){
  note.value=t
  clearTimeout(clearId)
  clearId=setTimeout(()=>note.value='',3200)
}
const owner=(o,k)=>Object.prototype.hasOwnProperty.call(o,k)
const draftIds=[...ids,'scratch']
function readFile(raw){
  if(typeof raw!=='string'||raw.length>18000000)throw Error()
  const p=JSON.parse(raw)
  if(!p||p.format!=='handbook-v1'||!lessonIds.includes(p.last)||!['dark','light'].includes(p.theme))throw Error()
  const data={last:p.last,started:p.started===undefined||p.started===true,theme:p.theme,scale:[.92,1,1.1,1.2].includes(p.scale)?p.scale:1}
  for(const [key,keys,type] of [
    ['verified',lessonIds,'boolean'],['done',lessonIds,'boolean'],['checks',ids,'boolean'],['drafts',draftIds,'string'],['inputs',draftIds,'string'],
    ['quiz',lessonIds.flatMap(k=>[0,1,2].map(i=>k+i)),'number']
  ]){
    const v=key==='verified'&&p.verified===undefined?{}:p[key]
    if(!v||typeof v!=='object'||Array.isArray(v))throw Error()
    data[key]={}
    for(const k of Object.keys(v)){
      if(!keys.includes(k)||typeof v[k]!==type)throw Error()
      if(type==='number'&&(!Number.isInteger(v[k])||v[k]<0||v[k]>2))throw Error()
      if(type==='string'&&v[k].length>100000)throw Error()
      if(owner(v,k))data[key][k]=v[k]
    }
  }
  return data
}
export function importVerification(raw){
  if(typeof raw!=='string'||raw.length>16000)throw Error()
  const report=JSON.parse(raw)
  if(report?.format!=='handbook-lab-v1'||!Array.isArray(report.passed)||!report.passed.length||report.passed.some(k=>!lessonIds.includes(k)))throw Error()
  let added=0
  for(const k of report.passed)if(!book.verified[k]){book.verified[k]=true;added++}
  return added
}
export function backup(){return JSON.stringify({format:'handbook-v1',...book},null,2)}
export function restore(text){Object.assign(book,readFile(text))}
let started=false
export function activate(){
  if(started)return
  started=true
  try {
    const s=localStorage.getItem(storageKey)??localStorage.getItem(oldKey)
    if(s)restore(s)
    localStorage.setItem(storageKey,backup())
  }catch{unavailable.value=true}
  watch(book,()=>{
    try{localStorage.setItem(storageKey,backup());unavailable.value=false}
    catch{unavailable.value=true}
  })
}
export function download(data,name,type='text/plain;charset=utf-8'){
  const link=document.createElement('a')
  const url=URL.createObjectURL(new Blob([data],{type}))
  link.href=url;link.download=name
  document.body.append(link);link.click();link.remove()
  setTimeout(()=>URL.revokeObjectURL(url),15000)
}
export function labs(){
  download(Uint8Array.from(atob(exerciseZip),c=>c.charCodeAt(0)),'pytorch-labs.zip','application/zip')
}
export async function copyText(s){
  try{await navigator.clipboard.writeText(s);tell('已复制到剪贴板');return}
  catch{
    const el=document.createElement('textarea')
    el.value=s;el.style='position:fixed;left:-2000px';document.body.append(el);el.select()
    let copied=false
    try{copied=document.execCommand('copy')}catch{}
    el.remove();tell(copied?'已复制到剪贴板':'浏览器限制了复制，请手动选择文本。')
  }
}

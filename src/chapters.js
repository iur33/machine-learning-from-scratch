import {inflateSync, strFromU8} from 'fflate'
import {catalog,sheets} from '../.generated/book.js'

// Keep searchable text available, inflate the KaTeX markup for the open page only.
export const chapters=catalog
export const topics=Object.values(chapters).filter(c=>c.no!=='00')
export const groups=[...new Set(topics.map(c=>c.group))].map(group=>({
  label:group,no:topics.find(c=>c.group===group).no[0],items:topics.filter(c=>c.group===group)
}))
const cache=new Map()
export function getChapter(id){
  if(!Object.hasOwn(chapters,id))id=topics[0].id
  if(cache.has(id))return cache.get(id)
  const info=chapters[id]
  const bytes=Uint8Array.from(atob(sheets[id]),s=>s.charCodeAt(0))
  const [intro,...parts]=JSON.parse(strFromU8(inflateSync(bytes)))
  const data={...info,intro,sections:info.sections.map((s,i)=>({...s,parts:parts[i]}))}
  if(cache.size>3)cache.delete(cache.keys().next().value)
  cache.set(id,data)
  return data
}

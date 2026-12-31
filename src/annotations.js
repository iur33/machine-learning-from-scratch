// Map text to DOM positions without changing the HTML owned by Vue, KaTeX or
// the syntax highlighter. A newline separates paragraphs, never inline spans.
const ignore='button,textarea,input,select,summary,script,style,svg,.tex,.katex-mathml,.pan-hint,.code-header,.example-options,.lesson-figure'
const source='.lead,.prose,h1,h2,.listing pre code,.book-title-en'
const row='p,li,h1,h2,h3,h4,pre,th,td,.formula,samp,.expected>div,.expected>strong,blockquote'
export function indexArticle(article){
  const walker=document.createTreeWalker(article,NodeFilter.SHOW_TEXT)
  const parts=[],sections=new Map()
  let text='',prior
  for(let node; (node=walker.nextNode());){
    const el=node.parentElement
    if(!el.closest(source)||el.closest(ignore)||!node.length)continue
    if(!node.data.trim()&&!el.closest('pre,p,li,td,th'))continue
    const block=el.closest(row)||el.closest(source)
    if(prior&&block!==prior)text+='\n'
    prior=block
    const section=el.closest('[data-section]')?.dataset.section||''
    if(!sections.has(section))sections.set(section,text.length)
    const start=text.length
    text+=node.data
    parts.push({node,start,end:text.length,section})
  }
  function capture(range){
    // Selection endpoints may be element boundaries (triple click, Safari)
    // or characters inside nested, styled inline elements.
    const hits=parts.filter(p=>range.intersectsNode(p.node))
    if(!hits.length)return
    const first=hits[0],last=hits.at(-1)
    const a=first.start+(range.startContainer===first.node?range.startOffset:0)
    const b=last.end-(range.endContainer===last.node?last.node.length-range.endOffset:0)
    const slice=text.slice(a,b),quote=slice.trim()
    if(!quote)return
    const at=a+slice.indexOf(quote)
    const section=parts.find(p=>p.end>at).section
    return {section,start:at-sections.get(section),quote,
      before:text.slice(Math.max(0,at-48),at),after:text.slice(at+quote.length,at+quote.length+48)}
  }
  function locate({section,start,quote,before,after}){
    // Prefer the original section and the longest matching surrounding text.
    // Keep ambiguous excerpts in the list without pinning them to the wrong word.
    const original=sections.get(section)
    let best=-1,score=-1
    for(let pos=text.indexOf(quote);pos!==-1;pos=text.indexOf(quote,pos+1)){
      const first=parts.find(p=>p.end>pos)
      if(!first||first.start>pos||first.section!==section)continue
      let left=0,right=0
      while(left<before.length&&before.at(-1-left)===text[pos-1-left])left++
      while(right<after.length&&after[right]===text[pos+quote.length+right])right++
      const rank=left+right+(original+start===pos ? .5 : 0)
      if(rank>score){best=pos;score=rank}
      else if(rank===score)best=-1
    }
    if(best<0)return
    const end=best+quote.length
    const range=document.createRange(),spans=[]
    for(const p of parts){
      if(p.end<=best)continue
      if(p.start>=end)break
      const r=document.createRange()
      r.setStart(p.node,Math.max(best-p.start,0))
      r.setEnd(p.node,Math.min(end,p.end)-p.start)
      spans.push(r)
    }
    if(!spans.length)return
    range.setStart(spans[0].startContainer,spans[0].startOffset)
    range.setEnd(spans.at(-1).endContainer,spans.at(-1).endOffset)
    return {range,spans}
  }
  return {capture,locate}
}

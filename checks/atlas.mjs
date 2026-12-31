/** Cover every page at breakpoints that exposed reader, figure and math layout errors. */
import {chromium,webkit} from 'playwright-core'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const src=JSON.parse(readFileSync('.generated/chapters.json','utf8'))
const base=process.env.BOOK_URL||new URL('../dist/深度学习与大模型后训练.html',import.meta.url).href
const browser=process.env.BOOK_BROWSER==='chrome'?await chromium.launch({channel:'chrome',headless:true}):await webkit.launch({headless:true})
const page=await browser.newPage({offline:base.startsWith('file:'),viewport:{width:1248,height:860},locale:'zh-CN'})
const widths=(process.env.WIDTHS||'320,390,768,921,1120,1248,1440').split(',').map(Number)
const widthsLarge=(process.env.LARGE_WIDTHS||'320,390,1248').split(',').map(Number).filter(Boolean)
const stats=[],errors=[]
page.on('pageerror',e=>errors.push(e.message.slice(0,220)))
page.on('console',m=>{if(m.type()==='error'||m.text().includes('Hydration'))errors.push(m.text().slice(0,220))})
page.on('request',r=>{if(/^https?:/.test(r.url())&&(base.startsWith('file:')||new URL(r.url()).origin!==new URL(base).origin))errors.push('Unexpected network request')})
async function size(w){
  await page.setViewportSize({width:w,height:w>=768?850:840})
}
async function trial(w,scale,topic){
  await size(w)
  const result=await page.evaluate(async c=>{
    await document.fonts.ready
    await new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f)))
    const many=s=>[...document.querySelectorAll(s)]
    const find=s=>document.querySelector(s)
    const bad=[],wide=[],inline=[]
    const pageWidth=document.documentElement.scrollWidth
    if(pageWidth-innerWidth>1)bad.push('whole page '+pageWidth)
    const main=find('#reading'),a=find('article'),title=find('h1')
    if(!a||main.clientWidth<Math.min(innerWidth*.8,565))bad.push('narrow reader '+main?.clientWidth)
    if(title.innerText.length<4||find('.headline').clientWidth<Math.min(.75*innerWidth,475)||title.clientWidth<Math.min(145,.42*innerWidth))bad.push('narrow heading '+title.clientWidth)
    if(c.no!=='00'){
      if(!find('.lesson-figure')||!find('.self-check')||!find('.chapter-actions')||!find('.listing'))bad.push('missing block')
      if(many('.choices').length<2||many('.choices button').length!==many('.choices').length*3)bad.push('questions')
    }
    const forms=many('.formula')
    if(forms.length!==c.formulas||find('.katex-error'))bad.push('formula count')
    if(many('article[data-section],article [data-section]').length!==c.sections)bad.push('sections')
    if(many('.katex-display').some(x=>!x.querySelector('.katex-html')||x.clientHeight<4))bad.push('missing KaTeX')
    const targets='.code-header,.listing.wrapping pre,.bar,.headline,.crumb,.lesson-meta,.lead,.lead p,.lesson-figure,.figure-readout,.tf-foot,.path-box,.path-buttons,.pn-links,.lesson-figure>div,.lesson-figure>figcaption,.prose>p,.prose li,.prose>blockquote,.chapter-block h2,.listing,.self-check,.choices,.turn-page,.chapter-actions,.intro'
    for(const el of many(targets)){
      if(el.clientWidth<1||el.closest('table'))continue
      const b=el.scrollWidth-el.clientWidth
      if(b>2)bad.push([el.className||el.tagName,b,el.innerText.slice(0,30)])
    }
    for(const [i,el] of forms.entries()){
      const {left,right}=el.getBoundingClientRect()
      let excess=el.scrollWidth-el.clientWidth
      for(const box of el.querySelectorAll('.katex-display>.katex>.katex-html>.base')){
        const b=box.getBoundingClientRect()
        excess=Math.max(excess,Math.ceil(left-b.left),Math.ceil(b.right-right))
      }
      if(excess>2)wide.push([i+1,excess])
      if(el.scrollHeight>el.clientHeight+2)bad.push(['clipped height',i+1])
    }
    for(const el of many('.prose p>.katex,.lead p>.katex,.prose li>.katex,.prose blockquote .katex')){
      if(el.scrollWidth>el.clientWidth+3)inline.push([el.scrollWidth-el.clientWidth,el.querySelector('annotation')?.textContent.slice(0,70)])
    }
    return {bad,wide,inline,px:a.clientWidth,math:many('.katex').length,fig:many('article .lesson-figure').length}
  },topic)
  stats.push({w,scale,id:topic.id,...result})
}
try{
 await page.goto(base)
 await page.waitForSelector('.bar')
 for(const {id,no,title,sections,intro} of Object.values(src)){
   if(process.env.PAGES&&!process.env.PAGES.split(',').includes(id))continue
   const topic={id,no,sections:sections.length,formulas:[...intro,...sections.flatMap(s=>s.parts)].reduce((n,p)=>n+((p.html||'').match(/class="equation"/g)||[]).length,0)}
   await page.evaluate(id=>{location.hash=id},id)
   await page.waitForSelector('#'+id+'-'+sections[0].id,{state:'attached'})
   await page.waitForFunction(t=>document.title.includes(t),title)
   for(const w of widths)await trial(w,1,topic)
   if(widthsLarge.length){
     await size(1440)
     await page.locator('.outline .type-size button').last().click()
     await page.locator('.outline .type-size button').last().click()
     for(const w of widthsLarge)await trial(w,1.2,topic)
     await size(1440)
     await page.locator('.outline .type-size button').nth(1).click()
   }
 }
}finally{
 await browser.close()
 writeFileSync(process.env.REPORT||'.generated/atlas.json',JSON.stringify({stats,errors},null,1))
}
const issues=stats.filter(x=>x.bad.length||x.wide.length||x.inline.length)
for(const w of widths){
 const visible=stats.filter(t=>t.w===w&&t.scale===1)
 console.log(w+'px',visible.length,'pages',visible.reduce((s,t)=>s+t.fig,0),'figures',visible.reduce((s,t)=>s+t.math,0),'math spans, horizontally scrollable equations:',visible.reduce((s,t)=>s+t.wide.length,0))
}
console.log('Total page/size combinations:',stats.length,'Issues:',issues.length,'Errors:',errors.length)
if(issues.length)console.log(JSON.stringify(issues.slice(0,3)).slice(0,620))
assert.deepEqual(errors,[])
assert.equal(issues.length,0)

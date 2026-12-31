// Run against the self-contained book in a fresh offline browser profile.
import assert from 'node:assert/strict'
import {chromium, webkit} from 'playwright-core'

const base=new URL('../dist/从零学机器学习.html#axes/broadcast',import.meta.url).href
const browser=process.env.BOOK_BROWSER==='chrome'
  ?await chromium.launch({channel:'chrome',headless:true})
  :await webkit.launch({headless:true})
try{
  const page=await browser.newPage({offline:true,viewport:{width:320,height:850}})
  page.setDefaultTimeout(13500)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected network request')})
  const key='dl-handbook:v1'
  const quote='甲房小计是 3，减 2 得 1'
  const body='<b data-probe>月租</b> & 3'
  const paragraph=page.locator('article #axes-broadcast .prose p').filter({hasText:quote}).first()
  const control=name=>page.locator('[data-'+name+']:visible').first()
  const input=control('note-input')
  const settle=()=>page.evaluate(async()=>{
    await document.fonts.ready
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
  })
  const notes=()=>page.evaluate(k=>JSON.parse(localStorage.getItem(k)).annotations,key)
  async function inView(name){
    const el=control(name)
    await el.waitFor()
    const {x,y,width,height}=await el.boundingBox()
    assert(x>=-1&&y>=-1&&x+width<=page.viewportSize().width+1&&y+height<=page.viewportSize().height+1,name+' outside viewport')
  }
  // Reconstruct the range even if painting the highlight split the text nodes.
  async function range(select=false){
    await paragraph.waitFor()
    await settle()
    return paragraph.evaluate((p,{quote,select})=>{
      const start=p.textContent.indexOf(quote), end=start+quote.length
      const nodes=document.createTreeWalker(p,NodeFilter.SHOW_TEXT)
      const r=document.createRange()
      let pos=0
      for(let n=nodes.nextNode();n;n=nodes.nextNode()){
        const next=pos+n.length
        if(start>=pos&&start<next)r.setStart(n,start-pos)
        if(end>pos&&end<=next){r.setEnd(n,end-pos);break}
        pos=next
      }
      if(r.toString()!==quote)throw Error('Quote not found')
      if(select){
        const s=getSelection()
        s.removeAllRanges()
        s.addRange(r)
        p.dispatchEvent(new MouseEvent('mouseup',{bubbles:true}))
      }
      const rect=r.getClientRects()[0]
      return {x:rect.left+rect.width/2,y:rect.top+rect.height/2}
    },{quote,select})
  }
  async function reopen(expected){
    const {x,y}=await range()
    assert(x>0&&x<page.viewportSize().width&&y>0&&y<page.viewportSize().height,'Quote outside viewport')
    await page.mouse.click(x,y)
    await input.waitFor()
    assert.equal(await input.inputValue(),expected)
  }
  async function save(value){
    await input.fill(value)
    await control('note-save').click()
    await input.waitFor({state:'hidden'})
    await page.waitForFunction(([k,v])=>JSON.parse(localStorage.getItem(k)).annotations?.[0]?.body===v,[key,value])
    const list=await notes()
    assert.equal(list.length,1)
    assert.equal(list[0].chapter,'axes')
    assert.equal(list[0].quote,quote)
    assert(list[0].id)
    return list[0].id
  }

  await page.goto(base)
  await paragraph.waitFor()
  await settle()
  await paragraph.evaluate(p=>p.scrollIntoView({block:'center',behavior:'instant'}))
  await range(true)
  await inView('annotate')
  await control('annotate').click()
  await inView('note-input')
  await inView('note-save')
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
  const id=await save('月租减 2')
  await page.reload()
  await reopen('月租减 2')
  assert.equal(await save(body),id)

  // Older backups have no annotations field. Import must preserve existing notes.
  await page.setViewportSize({width:1280,height:850})
  await page.getByRole('button',{name:'学习进度',exact:true}).click()
  const legacy={format:'handbook-v1',last:'axes',theme:'light',done:{axes:true},checks:{},drafts:{scratch:'print(123)'},inputs:{},quiz:{}}
  page.once('dialog',d=>d.accept())
  await page.locator('input[data-backup]').setInputFiles({
    name:'legacy.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(legacy))
  })
  await page.waitForFunction(k=>JSON.parse(localStorage.getItem(k)).drafts.scratch==='print(123)',key)
  assert.equal((await notes())[0]?.id,id)
  await page.keyboard.press('Escape')

  await page.evaluate(()=>{location.hash='attention'})
  await page.locator('article .river').first().waitFor()
  await control('notes').click()
  const item=control('note-item')
  await item.waitFor()
  assert((await item.textContent()).includes(body))
  assert.equal(await page.locator('[data-probe]').count(),0)
  await item.locator('[data-note-jump]').click()
  await item.waitFor({state:'hidden'})
  await reopen(body)
  await control('note-delete').click()
  await control('note-confirm').waitFor()
  assert.equal((await notes())[0]?.id,id)
  await control('note-confirm').click()
  await page.waitForFunction(k=>JSON.parse(localStorage.getItem(k)).annotations?.length===0,key)
  await page.reload()
  await paragraph.waitFor()
  assert.deepEqual(await notes(),[])
  assert.deepEqual(errors,[])
  console.log('Offline annotations passed')
}finally{
  await browser.close()
}

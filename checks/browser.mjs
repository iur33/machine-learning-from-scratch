/**
 * Run using an existing headless WebKit or Chromium binary. Use BOOK_BROWSER
 * and BOOK_URL to test another engine or the local VitePress preview.
 * Creates a new profile, never reads the system browser's user data.
 */
import {chromium, webkit} from 'playwright-core'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {exercises} from '../src/exercises.js'
import {catalog} from '../src/catalog.js'
const challengeCount=Object.values(exercises).flat().length

const base=process.env.BOOK_URL || new URL('../dist/从零学机器学习.html',import.meta.url).href
const offline=base.startsWith('file:')
const browser=process.env.BOOK_BROWSER==='chrome'?await chromium.launch({channel:'chrome',headless:true}):await webkit.launch({headless:true})
const page=await browser.newPage({viewport:{width:1280,height:850},offline,acceptDownloads:true})
page.setDefaultTimeout(13500)
const errors=[],actions=[],issues=[]
page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,160))})
page.on('pageerror',e=>errors.push(e.message.slice(0,160)))
page.on('request',r=>{if(/^https?:/.test(r.url())&&(offline||new URL(r.url()).origin!==new URL(base).origin))errors.push('Unexpected network request')})
const loc=sel=>page.locator(sel)
const btn=name=>page.getByRole('button',{name,exact:true})
const click=async sel=>loc(sel).first().click()
const visible=async sel=>loc(sel).first().waitFor({state:'visible'})
const text=async sel=>loc(sel).first().innerText()
const pause=()=>page.evaluate(async()=>{await document.fonts.ready;await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))})
async function follow(hash){
  await page.evaluate(h=>{location.hash=h},hash)
  await page.waitForFunction(h=>location.hash==='#'+h,hash)
  await pause()
}
async function editor(s){await loc('.CodeMirror').evaluate((el,t)=>el.CodeMirror.setValue(t),s)}
const getEditor=async()=>loc('.CodeMirror').evaluate(el=>el.CodeMirror.getValue())
async function submit(name='提交判题'){
  await btn(name).click()
  await page.waitForFunction(()=>{
    const el=document.querySelector('.console-tabs [role=status]')
    return el && /通过|完成|中断|出错/.test(el.innerText)
  })
  return text('.console-tabs [role=status]')
}
async function viewports(){
 const widths=[320,360,375,390,425,480,530,531,580,640,680,681,760,810,811,880,920,921,1024,1119,1120,1200,1248,1280,1366,1440,1600,1920]
 const metrics=[]
 for(const section of ['attention','lora','guide','attention/ide','lora/ide/merge']){
   await follow(section)
   await visible(section.includes('ide')&&section!=='guide'?'.CodeMirror':'article')
   const variants=section.includes('/ide')?['normal']:['normal','large']
   for(const size of variants){
     if(size==='large'){
       await page.setViewportSize({width:1280,height:850})
       await loc('.outline button[aria-label="增大正文字号"]').click()
       await loc('.outline button[aria-label="增大正文字号"]').click()
     }
     for(const width of widths){
       await page.setViewportSize({width,height:width<680?790:840})
       await pause()
       const res=await page.evaluate(()=>{
         const wh=innerWidth
         const top=document.querySelector('header .bar')
         const reader=document.querySelector('#reading')
         const bad=[]
         if(document.documentElement.scrollWidth>wh+1)bad.push(['page',document.documentElement.scrollWidth-wh])
         if(reader && reader.clientWidth<(wh<920?Math.min(wh*.82,710):580))bad.push(['reader too narrow',reader.clientWidth])
         if(top.scrollWidth>top.clientWidth+1)bad.push(['header',top.scrollWidth-top.clientWidth])
         const count=s=>document.querySelectorAll(s).length
         if(count('.katex-error'))bad.push('formula')
         const targets='.lesson-figure, .figure-readout, .figure-foot, .prose>p, .prose li, .self-check, .headline, .bar, .control-line, .spec-inner, .chapter-block h2, .work-top, .tabs, .choices, .console-tabs, .editor-top, .rankbar, .crumb, .token-grid'
         for(const el of document.querySelectorAll(targets)){
           if(!el.clientWidth || el.closest('table'))continue
           if(el.scrollWidth-el.clientWidth>2)bad.push([el.className||el.tagName,el.scrollWidth-el.clientWidth,el.innerText.slice(0,27)])
         }
         for(const el of document.querySelectorAll('.katex-display')){
           const g=el.querySelector('.katex-html')
           if(!g||g.getBoundingClientRect().height<6||el.clientHeight<6)bad.push('empty display')
         }
         const eq=[...document.querySelectorAll('.formula')]
         return {bad,eq:eq.length,k:count('.katex'),horizontal:eq.filter(f=>f.scrollWidth-f.clientWidth>2).length}
       })
       if(res.bad.length)issues.push({section,width,size,bad:res.bad.slice(0,4)})
       if(width===1280||width===320)metrics.push([section,width,size,res.eq,res.k,res.horizontal])
     }
     if(size==='large')await loc('.outline .type-size button').nth(1).click()
   }
 }
 console.log('Layout:',widths.length,'widths, 3 pages × 2 text sizes, 2 workspaces.',JSON.stringify(metrics.slice(0,12)))
}
async function inlineExamples(){
 await page.setViewportSize({width:390,height:844})
 async function open(id,part){
   await follow(id+'/'+part+'/example')
   const box=loc('#'+id+'-'+part+' .listing.example[data-runtime="python"]')
   await box.waitFor()
   await page.waitForFunction(sel=>{
     const y=document.querySelector(sel)?.getBoundingClientRect().top
     return y>=document.querySelector('header').getBoundingClientRect().bottom-1&&y<150
   },'#'+id+'-'+part+' .listing.example[data-runtime="python"]')
   assert.equal(await box.locator('[data-output]').count(),0)
   return box
 }
 async function runBox(box,expected){
   await box.locator('[data-run]').click()
   const out=box.locator('[data-output]')
   await out.waitFor()
   assert.equal(await out.textContent(),expected)
   assert(!page.url().includes('/ide'))
 }
 const rows=await open('axes','layout')
 assert.equal(await loc('article [data-run]').count(),3)
 assert.equal(await loc('#axes-code [data-run]').count(),0)
 const first='[1, 2, -1]\n[[1, 2, -1]]'
 await runBox(rows,first)
 await rows.locator('[data-edit]').click()
 const area=rows.locator('[data-code]')
 const sample=await area.inputValue()
 await area.fill(sample.replace('X[0]','X[1]').replace('X[0:1]','X[1:2]'))
 assert((await rows.innerText()).includes('上次输出'))
 await runBox(rows,'[3, 0, 1]\n[[3, 0, 1]]')
 await area.fill('print("甲房 <i>月租</i>")')
 await runBox(rows,'甲房 <i>月租</i>')
 assert.equal(await rows.locator('[data-output] i').count(),0)
 await area.fill('X = [2]\nprint(X[1])')
 await rows.locator('[data-run]').click()
 await rows.locator('.failed [data-output]').waitFor()
 assert.match(await rows.locator('[data-output]').textContent(),/第 2 行.*下标越界/)
 await area.fill('while True:\n    pass')
 await rows.locator('[data-run]').click()
 await rows.locator('[data-stop]').click()
 assert((await rows.innerText()).includes('已停止'))
 await rows.locator('[data-reset]').click()
 await runBox(rows,first)
 await runBox(await open('axes','broadcast'),'6 1\n6 -3')
 await runBox(await open('axes','matrix'),'3 1 4100')
 assert.equal(await rows.locator('[data-output]').textContent(),first)
 for(const [topic,part] of [['axes','broadcast'],['axes','code'],['softmax','code']]){
   await follow(topic+'/'+part+'/tensor')
   const sel='#'+topic+'-'+part+' [data-runtime="torch"]'
   await page.waitForFunction(s=>{
     const y=document.querySelector(s)?.getBoundingClientRect().top
     return y>=document.querySelector('header').getBoundingClientRect().bottom-1&&y<150
   },sel)
   const target=loc(sel)
   assert.equal(await target.locator('[data-run]').count(),0)
   assert.equal(await target.locator('[data-edit],.colab,[data-output]').count(),0)
   assert((await target.locator('code').textContent()).includes('import torch'))
   assert.equal(await target.locator('[data-expected] strong').textContent(),'预期输出')
   const output=await target.locator('[data-expected] samp').textContent()
   if(part==='broadcast')assert.equal(output.replace(/\s/g,''),'tensor([[6,1],[6,-3]])')
   else if(topic==='axes')assert.equal(output,'3.0\n1.0\n4100.0')
   else assert(output.includes('1.386294')&&output.includes('-0.7500'))
   await target.locator('[data-wrap]').click()
   assert.equal(await target.locator('[data-expected] samp').textContent(),output)
 }
 const sum=await open('setup','judge')
 await runBox(sum,'10')
 await sum.locator('[data-stdin]').fill('4 8')
 await sum.locator('[data-stdin]').press('Control+Enter')
 await page.waitForFunction(()=>document.querySelector('#setup-judge [data-output]')?.textContent==='12')
 await follow('axes/ide/axes')
 await visible('.CodeMirror')
 await btn('自由运行').click()
 assert.equal(await getEditor(),'print(7)','Inline examples overwrote a saved IDE draft')
 await follow('guide')
 console.log('Inline Python: 4 examples, output, editing, input, error line, stop, reset and independent IDE draft OK.')
}
async function workflow(){
 await visible('.pn-links a')
 assert.equal(await text('.book-title-en'),'Machine Learning from Scratch')
 assert.deepEqual(await loc('.pn-links a').evaluateAll(es=>es.map(a=>a.hash)),catalog.map(c=>'#'+c.id))
 assert.equal(await loc('.path-box button').count(),0)
 assert.equal(await loc('.path-more').count(),0)
 assert.equal(await loc('.path-actions .btn').getAttribute('href'),'#axes')
 assert.equal(await loc('.chapter-actions .btn.primary').getAttribute('href'),'#axes')
 assert.equal(await loc('.path-nodes li').count(),9)
 console.log('New reader: one ordered table of contents, all 48 sections, starting at 1.1.')
 await page.setViewportSize({width:320,height:820})
 await follow('setup/gradients')
 const codeBox=loc('#setup-gradients .listing')
 const wrap=codeBox.locator('button[data-wrap]')
 const shell=codeBox.locator('pre')
 const raw=await shell.textContent()
 assert(raw.includes('--step 1e-5'))
 const fits=async()=>shell.evaluate(el=>el.scrollWidth-el.clientWidth<=2)
 assert(await fits(),'gradient command clipped')
 await wrap.click()
 assert.equal(await wrap.getAttribute('aria-pressed'),'false')
 assert.equal(await shell.evaluate(el=>getComputedStyle(el).whiteSpace),'pre')
 await wrap.click()
 assert(await fits(),'gradient command did not wrap')
 assert.equal(await shell.textContent(),raw)
 // The shortcut appears only after scrolling. A page at the top cannot catch text covered by it.
 for(const width of [320,344,345,384,385,390,680,681,920,921,1119,1120,1320]){
   await page.setViewportSize({width,height:820})
   await page.evaluate(()=>scrollTo(0,900))
   await visible('.to-top')
   const fitsBar=await loc('.to-top').evaluate(el=>{
     const box=el.getBoundingClientRect(), bar=el.closest('.bar')
     const inside=box.bottom<=bar.getBoundingClientRect().bottom+1
     const beside=box.left>=document.querySelector('#reading').getBoundingClientRect().right
     return (inside||beside)&&bar.scrollWidth<=bar.clientWidth+1&&box.right<=innerWidth
   })
   assert(fitsBar,'scroll shortcut overlaps the reader at '+width)
   await btn('回到顶部').click()
   await page.waitForFunction(()=>scrollY===0&&!document.querySelector('.to-top'))
 }
 await page.setViewportSize({width:1320,height:860})
 await follow('guide/sources')
 await visible('#source-topic')
 assert.equal(await loc('#source-topic option').count(),catalog.length)
 for(const [id,source] of [['lora','PEFT'],['design','显存'],['attention','Transformer']]){
   await loc('#source-topic').selectOption(id)
   await page.waitForFunction(s=>document.querySelector('.source-notes').innerText.includes(s),source)
   assert.equal(await loc('.source-open').getAttribute('href'),'#'+id)
 }
 await click('.source-open')
 await visible('.river')
 for(const [query,route] of [['4.1','attention'],['Self Attention','attention'],['LoRA','lora'],['６．２','lora'],['GRPO','grpo'],['Softmax','softmax']]){
   await btn('搜索章节和练习').click()
   await page.getByRole('searchbox').fill(query)
   await pause()
   assert.equal(await loc('.result').first().getAttribute('href'),'#'+route,query)
   await page.keyboard.press('Escape')
 }
 await click('button[aria-label="选取查询 钻进"]')
 await btn('因果').click()
 assert.equal(await loc('.token-grid button.blocked').count(),2)
 await click('.outline a[href="#attention/shapes"]')
 await page.waitForFunction(()=>Math.abs(document.querySelector('#attention-shapes').getBoundingClientRect().top-93)<15)
 assert.match(await text('.matrices+.figure-readout'),/“它” × 第 1 列“小猫”[\s\S]*2 × 2 \+ 0.2 × 0 = 4/)
 await click('.last-matrix button')
 assert.match(await text('.matrices+.figure-readout'),/1 × 2 \+ 0 × 0 = 2/)
 assert.equal(await text('.grid-heat button[aria-pressed=true]'),'0.679')
 await click('.tex summary')
 assert((await loc('.tex[open] code').first().textContent()).length>8)
 await click('.heat-options input')
 assert.equal(await loc('.grid-heat button.void').count(),6)
 await loc('.heat-options input').nth(1).click()
 assert.equal(await loc('.grid-heat button.void').count(),10)
 await click('.choices button:nth-child(2)')
 assert.match(await text('.self-check p'),/回答正确/)
 await btn('切换深色模式').click()
 await page.reload({waitUntil:'domcontentloaded'})
 await visible('html[data-theme="dark"] .self-check p')
 await btn('切换浅色模式').click()
 await btn('搜索章节和练习').click()
 await page.getByRole('searchbox').fill('首步梯度')
 await page.keyboard.press('Enter')
 await visible('#lora-backward')
 assert.match(page.url(),/#lora\/backward/)
 await loc('.rankbar select').selectOption({label:'2'})
 assert.match(await text('.rankbar'),/16,384/)
 await loc('.budget-input select').first().selectOption('3,2')
 await loc('.budget-input select').nth(2).selectOption({label:'2'})
 assert.match(await text('.comparison+.figure-readout'),/没有减少/)
 await click('.transfer-controls label')
 assert.match(await text('.transfer-result'),/0\.90/)
 await click('.step-tabs button:last-child')
 assert.match(await text('.gradient-grid'),/−10/)
 const [downloaded]=await Promise.all([page.waitForEvent('download'),click('.tools button')])
 assert.equal(downloaded.suggestedFilename(),'pytorch-labs.zip')
 assert.equal(await page.locator('.book-imprint a[download]').count(),offline?0:1)
 const companion=fileURLToPath(new URL('../dist/pytorch-labs.zip',import.meta.url))
 assert.deepEqual(readFileSync(await downloaded.path()),readFileSync(companion))
 await click('a.heroPractice');await visible('.CodeMirror')
 await btn('自由运行').click()
 await editor('a = input()\nprint(a, end="!")\nprint(sum(map(int,input().split())))')
 await loc('.input-side textarea').fill('手册\n3 4')
 assert.equal(await submit('运行'),'运行完成')
 assert.match(await text('.output-side pre'),/手册!7/)
 await editor('while True:\n    pass')
 await btn('运行').click();await btn('停止').click()
 assert.match(await text('.console-body'),/已停止/)
 await editor('print(7)')
 await btn('运行').click();await page.waitForFunction(()=>document.querySelector('.output-side pre')?.innerText==='7')
 await btn('手写判题').click()
 const initial=await getEditor()
 await visible('.CodeMirror')
 await page.locator('.CodeMirror').click()
 await page.keyboard.press('Control+End')
 await page.keyboard.press('Enter')
 await page.keyboard.type('# abc')
 assert((await getEditor()).includes('# abc'))
 await page.reload({waitUntil:'domcontentloaded'})
 await visible('.CodeMirror')
 assert((await getEditor()).includes('# abc'))
 await editor(initial)
 const fail=await submit()
 assert.match(fail,/0 \/ 5/)
 await btn('查看参考实现').click()
 assert.match(await submit('试跑参考解'),/参考解 · 5 \/ 5/)
 assert.equal(await getEditor(),initial)
 await btn('学习进度').click();assert((await text('.stats')).includes('0 / '+challengeCount));await btn('关闭').click()
 for(const [topic,tasks] of Object.entries(exercises)){
   for(const ex of tasks){
     await follow(topic+'/ide/'+ex.id)
     await visible('.CodeMirror')
     assert.equal(await text('.spec h1'),ex.label)
     await editor(ex.ref)
     const n=ex.cases.length
     const status=await submit()
     assert(status.includes(n+' / '+n),status+': '+(await text('.console-body')).slice(0,180))
     await btn('自定义输入').click()
     const names=ex.starter.match(/^def solve\(([^)]*)\)/m)[1].split(',').map(k=>k.trim())
     const prompt=await text('.input-side p')
     assert(prompt.includes(ex.cases[0][1].length+' 个参数')&&prompt.includes(names.join('、')),ex.id+': '+prompt)
     await loc('.input-side textarea').fill('[]')
     assert.match(await submit('运行'),/中断/)
     await btn('自定义输入').click()
     await loc('.input-side textarea').fill(JSON.stringify(ex.cases.at(-1)[1]))
     assert.match(await submit('运行'),/1 \/ 1/)
     actions.push(ex.id)
   }
 }
 await follow('lora/ide/merge');await visible('.CodeMirror')
 await editor('def solve(W, A, B, alpha):\n    return W')
 assert.match(await submit(),/1 \/ 3/)
 await editor('def solve(:\n pass')
 await submit()
 assert.match(await text('.output-side'),/SyntaxError/)
 await btn('学习进度').click()
 assert((await text('.stats')).includes(challengeCount+' / '+challengeCount))
 await loc('input[type=file]:not([data-backup])').setInputFiles({name:'module.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify({format:'handbook-lab-v1',passed:['attention','lora']}))})
 await page.waitForFunction(()=>document.querySelector('.stats').innerText.includes('2 / 48'))
 await click('.progress-topic input[type=checkbox]')
 const [exported]=await Promise.all([page.waitForEvent('download'),btn('导出备份').click()])
 const data=readFileSync(await exported.path(),'utf8')
 assert(JSON.parse(data).done.sft)
 assert(JSON.parse(data).verified.attention && JSON.parse(data).verified.lora)
 await click('.progress-topic input[type=checkbox]')
 page.on('dialog',e=>e.accept())
 await loc('.pop input[data-backup]').setInputFiles({name:'export.json',mimeType:'application/json',buffer:Buffer.from(data)})
 await page.waitForFunction(n=>document.querySelector('.stats').innerText.includes('1 / '+n),catalog.length)
 await loc('.pop input[data-backup]').setInputFiles({name:'bad.json',mimeType:'application/json',buffer:Buffer.from('{}')})
 await page.waitForFunction(()=>document.querySelector('.notice')?.innerText.includes('格式不正确'))
 assert((await text('.stats')).includes('1 / '+catalog.length))
 await page.keyboard.press('Escape')
 await page.setViewportSize({width:390,height:844})
 await btn('打开目录').click()
 await page.locator('.menu-group>button').filter({hasText:'构建 Transformer'}).click()
 await click('.menu-title a[href="#attention"]')
 await visible('.river')
 await click('.tiny-practice');await visible('.CodeMirror')
 await btn('自由运行').click()
 assert.equal(await getEditor(),'print(7)')
 await btn('运行').click()
 await page.waitForFunction(()=>document.querySelector('.output-side pre')?.innerText==='7')
 await btn('打开目录').click()
 await click('.mobile-entries a[href="#guide"]')
 await visible('#guide-setup')
 assert.equal(await loc('.path-more').getAttribute('href'),'#attention')
 assert.deepEqual(await loc('.pn-links a').evaluateAll(es=>es.map(a=>a.hash)),catalog.map(c=>'#'+c.id))
 await click('.path-actions .btn')
 await visible('#axes-product')
 await click('.turn-page a:last-child')
 await page.waitForURL('**#prob')
 await visible('.turn-page a[href="#axes"]')
 assert.equal(await loc('.turn-page a').first().getAttribute('href'),'#axes')
 console.log('Workflow OK:',actions.join(', '), 'and free I/O, cancellation, backups, custom cases, navigation, rendering and ZIP')
}
try{
 await page.goto(base,{waitUntil:'load'})
 if(!offline)await page.waitForTimeout(500)
 if(!process.env.ONLY_LAYOUT){await workflow();await inlineExamples()}
 if(!process.env.ONLY_WORKFLOW)await viewports()
 if(issues.length)console.log('Layout issues:',issues.length,JSON.stringify(issues.slice(0,8)))
 assert.equal(issues.length,0)
 assert.deepEqual(errors,[])
 console.log('Browser OK, offline:',offline)
}catch(e){
 console.log('Browser issues',errors.slice(0,3),page.url().split('#').at(-1),(await page.locator('body').innerText()).slice(-400))
 if(process.env.DEBUG_SHOT)await page.screenshot({path:process.env.DEBUG_SHOT})
 throw e
}finally{await browser.close()}

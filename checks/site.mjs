import {chromium,webkit} from 'playwright-core'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const base=process.env.BOOK_URL
assert(base?.startsWith('http://127.0.0.1:'))
const chapters=JSON.parse(readFileSync('.generated/chapters.json','utf8'))
const browser=process.env.BOOK_BROWSER==='chrome'?await chromium.launch({channel:'chrome',headless:true}):await webkit.launch()
const errors=[]
// A direct chapter can paint before its JS chunk has attached handlers.
// Hold the scripts, use the visible control twice, then expect one ZIP.
async function earlyDownload(browser,base,cancel=false){
  const page=await browser.newPage({locale:'zh-CN',viewport:{width:1280,height:850},acceptDownloads:true})
  const downloads=[]
  const gate=Promise.withResolvers()
  page.on('download',download=>downloads.push(download))
  page.on('pageerror',error=>errors.push(error.message.slice(0,140)))
  await page.route('**/*.js',async route=>{
    await gate.promise
    await route.continue()
  })
  try{
    await page.goto(base+'lora.html',{waitUntil:'commit'})
    const button=page.locator(cancel?'.chapter-actions button':'.tools button').first()
    await button.waitFor()
    assert.equal(await page.evaluate(()=>document.documentElement.dataset.theme),undefined)
    await button.click()
    if(cancel)await page.locator('article h1').first().click()
    else await button.click()
    assert.equal(downloads.length,0)
    const ready=page.waitForEvent('download',{timeout:12000})
    gate.resolve()
    if(cancel){
      // Clicking elsewhere during load must discard the old download.
      await page.waitForFunction(()=>document.documentElement.dataset.theme)
      await page.waitForLoadState('load')
      assert.equal(downloads.length,0)
      await button.click()
    }
    const first=await ready
    assert.equal(first.suggestedFilename(),'pytorch-labs.zip')
    assert.deepEqual(readFileSync(await first.path()),readFileSync('dist/pytorch-labs.zip'))
    await page.waitForLoadState('load')
    assert.equal(downloads.length,1)
    assert.deepEqual(errors,[])
    console.log(cancel?'Early download: cancellation and post-load click OK.':'Early download: one matching ZIP after two clicks before hydration.')
  }finally{
    gate.resolve()
    await page.close()
  }
}

// Neither the public page nor an HTML attachment viewed in a browser tab
// should register selection handlers or accept local annotation records.
async function webSelection(page,url){
  await page.goto(url+'#axes/broadcast')
  await page.locator('#axes-broadcast p').first().waitFor()
  await page.evaluate(()=>{
    const selection=window.getSelection(),range=document.createRange()
    range.selectNodeContents(document.querySelector('#axes-broadcast p'))
    selection.removeAllRanges();selection.addRange(range)
  })
  await page.waitForTimeout(130)
  assert(await page.evaluate(()=>window.getSelection().toString().includes('月租')))
  assert.equal(await page.locator('[data-notes],[data-annotate],.annotations').count(),0)
  const state=await page.evaluate(()=>JSON.parse(localStorage.getItem('dl-handbook:v1')))
  assert(!Object.hasOwn(state,'annotations'))
  await page.getByRole('button',{name:'学习进度',exact:true}).click()
  page.once('dialog',d=>d.accept())
  const data={...state,drafts:{scratch:'print(23)'},annotations:[{id:'demo',chapter:'axes',section:'broadcast',start:0,quote:'先只看月租',before:'',after:'',body:'sample'}]}
  await page.locator('input[data-backup]').setInputFiles({name:'local.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(data))})
  await page.waitForFunction(()=>JSON.parse(localStorage.getItem('dl-handbook:v1')).drafts.scratch==='print(23)')
  assert(await page.evaluate(()=>!Object.hasOwn(JSON.parse(localStorage.getItem('dl-handbook:v1')),'annotations')))
  await page.keyboard.press('Escape')
}

try{
  await earlyDownload(browser,base)
  await earlyDownload(browser,base,true)
  for(const js of [false,true]){
    const page=await browser.newPage({javaScriptEnabled:js,locale:'zh-CN'})
    page.setDefaultTimeout(14000)
    page.on('console',m=>{if(m.type()==='error'||/hydration/i.test(m.text()))errors.push(m.text().slice(0,140))})
    page.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url()])})
    page.on('pageerror',e=>errors.push(e.message.slice(0,140)))
    await page.route('**/*',async r=>{
      const u=new URL(r.request().url())
      if(u.protocol.startsWith('http')&&!u.href.startsWith(base)){errors.push(u.origin);await r.abort()}
      else await r.continue()
    })
    for(const [key,c] of Object.entries(chapters)){
      const url=base+(key==='guide'?'index':key)+'.html'
      const response=await page.goto(url,{waitUntil:'load'})
      assert(response.ok(),key)
      if(js)await page.waitForFunction(()=>document.documentElement.dataset.theme&&document.title.endsWith(' · 从零学机器学习'))
      assert.equal((await page.locator('.brand').first().innerText()).trim(),'从零学机器学习',key)
      assert(!(await page.title()).includes('从零学机器学习 · 从零学机器学习'),key)
      assert.equal(await page.locator('#'+key+'-'+c.sections[0].id).count(),1,key)
      if(c.no!=='00')assert((await page.locator('.katex').count())>0,key)
      assert.equal(await page.locator('.katex-error').count(),0,key)
      assert.equal(await page.locator('footer.book-imprint a').count(),js?6:5,key)
      if(js&&key==='lora'){
        const link=page.locator('.book-imprint a[download]')
        const [saved]=await Promise.all([page.waitForEvent('download'),link.click()])
        assert.equal(saved.suggestedFilename(),'从零学机器学习.html')
        assert(readFileSync(await saved.path()).equals(readFileSync('dist/从零学机器学习.html')),'Stale HTML download')
        assert.equal(page.url(),url)
        console.log('Downloaded current single-file HTML and stayed on the same chapter.')
      }
      const issue=await page.locator('.book-imprint a[href*="/issues/new"]').getAttribute('href')
      assert.equal(new URL(issue).searchParams.get('template'),'reading.yml')
      assert(new URL(issue).searchParams.get('title')?.includes(c.short),key)
      if(errors.length)throw Error(key+' '+JSON.stringify(errors.slice(0,4)))
    }
    console.log('All',Object.keys(chapters).length,'direct HTML entries:',js?'interactive':'JavaScript disabled')
    if(js){
      await webSelection(page,base)
      await webSelection(page,base+'downloads/handbook-offline.html')
      console.log('Web reader and HTTPS-style download preview: normal selection, no notes or note imports.')
      await page.goto(base+'lora.html#attention/shapes')
      await page.locator('#attention-shapes').waitFor()
      await page.locator('.outline a[href="#attention/practice"]').first().click()
      await page.waitForURL('**/lora.html#attention/practice')
      await page.goBack()
      await page.waitForURL('**/lora.html#attention/shapes')
      await page.goto(base+'lora.html#missing-lesson')
      await page.locator('#lora-rank').waitFor()
      assert.deepEqual(errors,[])
    }
    await page.close()
  }
}finally{await browser.close()}

/** Exercise every figure and self-check in a throwaway, offline profile. */
import {chromium,webkit} from 'playwright-core'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {catalog} from '../src/catalog.js'
import {checkAffine} from './affine.mjs'
import {checkExamples} from './examples.mjs'

const quizzes=JSON.parse(readFileSync('.generated/quiz.json','utf8'))
const browser=process.env.BOOK_BROWSER==='chrome'?await chromium.launch({channel:'chrome',headless:true}):await webkit.launch()
const url=new URL('../dist/从零学机器学习.html',import.meta.url).href
const page=await browser.newPage({offline:true,locale:'zh-CN',viewport:{width:390,height:824}})
const errors=[]
let charts=0,explanations=0,changes=0
page.on('pageerror',e=>errors.push(e.message.slice(0,160)))
page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,160))})
page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected request')})
async function route(id){
  await page.evaluate(key=>{location.hash=key},id)
  await page.waitForSelector('#'+id+'-sources',{state:'attached'})
}
try{
  await page.goto(url)
  for(const {id,no} of catalog){
    await route(id)
    await checkExamples(page,{id,no})
    if(id==='axes')await checkAffine(page)
    const result=await page.evaluate(async({questions})=>{
      const select=(el,query)=>[...el.querySelectorAll(query)]
      const errors=new Set()
      let changes=0
      const figs=select(document,'article .lesson-figure')
      const mark=async(fig,note)=>{
        changes++
        await Promise.resolve()
        const invalid=/NaN|undefined|Infinity|null\b/.exec(fig.innerText)
        if(invalid)errors.add([note,invalid[0],fig.innerText.slice(0,44)].join(' '))
        for(const el of select(fig,'path, rect, line, circle, polyline, polygon')){
          if([...el.attributes].some(a=>/NaN|Infinity|undefined/.test(a.value)))errors.add(note+' invalid SVG')
        }
        if(fig.scrollWidth-fig.clientWidth>2)errors.add('width '+(fig.scrollWidth-fig.clientWidth)+' '+note)
      }
      await document.fonts.ready
      for(const fig of figs){
        const original=fig.innerText
        for(const field of select(fig,'input, select')){
          if(field.disabled||!field.isConnected)continue
          if(field.tagName==='SELECT'){
            const index=field.selectedIndex
            for(let i of [...new Set([0,Math.floor(field.options.length/2),field.options.length-1,index])]){
              field.selectedIndex=i
              field.dispatchEvent(new Event('change',{bubbles:true}))
              await mark(fig,'select '+field.value)
            }
          }else if(field.type==='range'||field.type==='text'){
            const values=field.type==='range'?[field.min,field.max,field.value]:['','xx','65+19',field.value]
            for(const v of values){
              field.value=v
              field.dispatchEvent(new Event('input',{bubbles:true}))
              await mark(fig,field.type+' '+v)
            }
          }else if(field.type==='checkbox'){
            field.click()
            await mark(fig,'toggle')
            field.click()
            await mark(fig,'toggle back')
          }
        }
        const buttons=select(fig,'button').filter(b=>!/(导出|下载|复制)/.test(b.innerText))
        for(const el of [...buttons,...buttons.filter(b=>/重置|复位/.test(b.innerText))]){
          if(el.isConnected&&!el.disabled){
            el.click()
            await mark(fig,'button '+el.innerText.slice(0,18))
          }
        }
        if(!original.trim())errors.add('empty chart')
      }
      const sets=select(document,'.choices')
      if(sets.length!==questions.length)errors.add('wrong quiz count')
      for(const [i,answers] of sets.entries()){
        const [,options,key,why]=questions[i]
        const buttons=select(answers,'button')
        for(const j of [0,1,2,key]){
          const b=buttons[j]
          if(!b.textContent.includes(options[j]))errors.add('option '+i)
          b.click()
          await Promise.resolve()
          const message=answers.parentElement.querySelector('[role=status]')
          if(!b.classList.contains(j===key?'right':'wrong')||!message?.textContent.includes(why))errors.add('feedback '+i)
        }
      }
      return {charts:figs.length,changes,questions:sets.length,errors:[...errors]}
    },{questions:quizzes[id]})
    charts+=result.charts
    changes+=result.changes
    explanations+=result.questions
    for(const message of result.errors)errors.push(id+' '+message)
  }
  await route('alignment')
  const controls=page.locator('figure button').filter({hasText:/导出/})
  assert((await controls.count())>=2)
  for(const button of await controls.all()){
    const [record]=await Promise.all([page.waitForEvent('download'),button.click()])
    assert(record.suggestedFilename().endsWith('.json'))
    const content=JSON.parse(readFileSync(await record.path(),'utf8'))
    assert.equal(content.seed,314159)
    if(content.view==='results'){
      assert.equal(content.predictions.length,13)
      assert.equal(content.total,13)
      assert(content.predictions.every(r=>r.gold===r.sft&&r.gold!==r.grpo4))
    }else{
      assert(content.series[content.view==='preferences'?'dpo':'grpo4'].length===11)
    }
  }
}finally{
  await browser.close()
}
console.log('Figure tests:',charts,'interactive figures,',changes,'control actions,',explanations,'quiz items with all choices. Issues:',errors.length)
if(errors.length)console.log(errors.slice(0,12))
assert.equal(charts,Object.keys(JSON.parse(readFileSync('scripts/figure-notes.json','utf8'))).length)
assert.equal(explanations,144)
assert.equal(errors.length,0)

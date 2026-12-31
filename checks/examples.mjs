/** Keep the examples a reader sees aligned across the prose, captions and controls. */
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const notes=JSON.parse(readFileSync('scripts/figure-notes.json','utf8'))
const text=el=>el.innerText().then(s=>s.replace(/\s+/g,' ').trim())
const values=el=>el.allTextContents().then(a=>a.map(Number))
const click=el=>el.evaluate(e=>e.click())
const setRange=(el,v)=>el.evaluate((input,n)=>{
  input.value=String(n)
  input.dispatchEvent(new Event('input',{bubbles:true}))
},v)

export async function checkExamples(page,{id,no}){
  const figures=page.locator('article .lesson-figure')
  const captions=await figures.evaluateAll(list=>list.map(f=>{
    const el=f.nextElementSibling, before=f.previousElementSibling
    const context=before?.matches('.prose,.lead')&&before.querySelector('p')?.textContent.trim()
    return [f.closest('section')?.dataset.section,context,el?.classList.contains('figure-notes'),el?.textContent]
  }))
  assert.equal(captions.length,Object.keys(notes).filter(k=>k.startsWith(id+'-')).length,id)
  captions.forEach(([section,context,hasNote,caption],i)=>{
    const key=id+'-'+(i+1)
    assert(section||['debug','interview'].includes(id),key+' needs the example before the figure')
    assert(context,key+' needs an introduction beside the example')
    assert(hasNote,key+' missing caption')
    assert.equal(caption.trim(),'图 '+no+'-'+(i+1)+' · 初始示例'+notes[key][1],key)
  })

  const first=figures.first()
  if(id==='softmax'){
    const table=first.locator('.sm-chart')
    assert.equal(await text(table.locator('[aria-pressed=true]')),'狗 1')
    assert.deepEqual(await values(table.locator('div>span')),[.5,.25,.25])
    assert.deepEqual(await values(table.locator('b')),[.5,-.75,.25])
    assert.match(await text(first),/1\.3863/)
  }
  if(id==='attention'){
    // A new example must reach the same row-wise probabilities in all three views.
    const tokens=['小猫','钻进','纸箱','它']
    const matrix=figures.nth(1),heat=figures.nth(2)
    const entries=await values(matrix.locator('.last-matrix button'))
    assert.equal(entries.length,16)
    assert.deepEqual(entries.slice(0,4),[2,0,1,.5])
    assert.deepEqual(entries.slice(12),[4,.28,2.2,1])
    assert.equal(await text(matrix.locator('.last-matrix [aria-pressed=true]')),'4')
    const weights=await values(heat.locator('.grid-heat button'))
    assert.equal(weights.length,16)
    assert.equal(weights[3],.166,'小猫 → 它')
    assert.equal(weights[12],.679,'它 → 小猫')
    assert.equal(await text(heat.locator('.grid-heat [aria-pressed=true]')),'0.679')
    for(let i=0;i<tokens.length;i++){
      await click(first.locator('.token-grid button').nth(i))
      const shown=await first.locator('.token-grid span').allTextContents()
      const exps=entries.slice(4*i,4*i+4).map(x=>Math.exp(x/Math.sqrt(2)))
      const z=exps.reduce((s,v)=>s+v,0)
      for(const [j,e] of exps.entries()){
        const pair=tokens[i]+' → '+tokens[j]
        assert.equal(shown[j],(100*e/z).toFixed(1)+'%',pair)
        assert.equal(weights[4*i+j],Number((e/z).toFixed(3)),pair)
      }
    }
    const causal=heat.getByRole('checkbox',{name:'因果掩码'})
    const cells=heat.locator('.grid-heat button')
    await click(cells.nth(3))
    await click(causal)
    assert.equal(await text(cells.nth(3)),'—')
    assert.match(await text(heat.locator('.heat-readout')),/因果掩码将其权重置零/)
    assert.equal(await text(cells.first()),'1.000')
    assert.equal(await text(cells.nth(12)),'0.679')
    await click(heat.locator('.mini'))
    assert.deepEqual(await values(cells),weights)
  }
  if(id==='sft'){
    const target=first.locator('.shift-board [aria-pressed=true]')
    const status=first.locator('.figure-readout')
    assert.equal(await text(target),'北')
    assert.match(await text(status),/4 个计分目标.*位置 1.*位置 2「北」/)
    await click(first.locator('.switcher button').last())
    assert.equal(await text(target),'京')
    assert.match(await text(status),/2 个计分目标.*位置 5.*位置 6「京」/)
    await click(first.locator('input'))
    assert.match(await text(status),/1 个计分目标/)
    await click(first.locator('input'))
    await click(first.locator('.switcher button').first())
    assert.equal(await text(target),'北')
  }
  if(id==='quant'){
    // Compare the fourth reconstructed weight; the first two always round to 0 in one block.
    const weight=first.locator('.quant-map span').nth(3*8+3)
    const slider=first.locator('input')
    assert.equal(await text(weight),'1')
    await click(first.locator('.switcher button').first())
    await setRange(slider,2)
    assert.equal(await text(weight),'1')
    await setRange(slider,5)
    assert.equal(await text(weight),'0')
    await click(first.locator('.switcher button').nth(1))
    assert.equal(await text(weight),'1')
  }
  if(id==='ppo'){
    const r=first.locator('input').first()
    const read=()=>first.locator('.clip-grid span').allTextContents()
    assert.deepEqual(await read(),['收益 2.4 · 斜率 0','收益 -3 · 斜率 -2'])
    await setRange(r,.5)
    assert.deepEqual(await read(),['收益 1 · 斜率 2','收益 -1.6 · 斜率 0'])
    await setRange(r,1.2)
    assert.match((await read())[0],/折点/)
    await setRange(r,1.5)
  }
  if(id==='grpo'||id==='stability'){
    const lengths=first.locator('.group-table select[aria-label$="长度"]')
    const coeffs=()=>values(first.locator('.group-table span+b'))
    assert.deepEqual(await lengths.evaluateAll(a=>a.map(v=>Number(v.value))),[1,3,2,2])
    assert.deepEqual(await coeffs(),[.433,-.0481,-.0722,-.0722])
    await lengths.last().selectOption('1')
    assert.equal((await coeffs())[3],-.1443)
    await click(first.locator('figcaption button').last())
    await click(first.locator('.switcher button').nth(1))
    assert.deepEqual((await coeffs()).slice(1),[-.0722,-.0722,-.0722])
    await click(first.locator('figcaption button').first())
    assert.deepEqual(await coeffs(),[0,0,0,0])
    await click(first.locator('figcaption button').last())
  }
}

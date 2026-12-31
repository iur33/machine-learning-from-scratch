/** The two views of 1.1 must reproduce every hand-calculated cell, even offline. */
import assert from 'node:assert/strict'

export async function checkAffine(page){
  const front=page.locator('[data-figure="affine"]')
  const back=page.locator('[data-figure="affine-grad"]')
  const button=(figure,j)=>figure.locator('.switcher button').nth(j)
  const cells=figure=>figure.locator('.ax2 button')
  const selected=figure=>figure.locator('.ax2 button[aria-pressed=true]')
  const values=async figure=>(await cells(figure).allTextContents()).map(t=>Number(t.replace('−','-')))
  const click=el=>el.evaluate(e=>e.click())
  const change=()=>click(front.locator('input'))
  const price=async()=>front.locator('.ax-price b').innerText()
  const before=page.viewportSize()
  await page.evaluate(()=>document.fonts.ready.then(()=>true))
  for(const width of [320,390,1280]){
    await page.setViewportSize({width,height:840})
    for(const fig of [front,back]){
      for(const control of await fig.locator('.switcher button').all()){
        await click(control)
        // An overflow:clip parent can hide the last column without widening the page.
        const clipped=await fig.evaluate(e=>{
          const bounds=e.getBoundingClientRect()
          return [...e.querySelectorAll('button,.ax-grid span,.ax-detail b,input')].filter(t=>{
            const r=t.getBoundingClientRect()
            return r.left<bounds.left||r.right>bounds.right+1||r.bottom>bounds.bottom+1
          }).map(t=>t.getAttribute('aria-label')||t.innerText)
        })
        assert.deepEqual(clipped,[],width+'px, '+await control.innerText())
      }
      await click(button(fig,0))
    }
  }
  await page.setViewportSize(before)
  assert.match(await selected(front).getAttribute('aria-label'),/甲房，月租，3/)
  assert.deepEqual(await values(front),[5,3,5,-1])
  assert.deepEqual(await front.locator('.ax-terms b').allTextContents(),
    ['1 × (−1) = −1','2 × 3 = 6','(−1) × 2 = −2'])
  assert.equal(await price(),'4000 + 100 = 4100 元/月')
  await change()
  assert.deepEqual(await values(front),[4,5,5,-1])
  assert.equal(await price(),'4000 + 300 = 4300 元/月')
  assert.deepEqual(await values(back),[10,1,2,-4,2,3])
  await click(button(front,1))
  assert.deepEqual(await values(front),[5,3,6,-3])
  await change()
  assert.deepEqual(await values(front),[6,1,6,-3])
  for(const [i,end] of ['206 万元','4100 元/月','206 万元','3700 元/月'].entries()){
    await click(button(front,0))
    await click(cells(front).nth(i))
    assert((await price()).endsWith('= '+end))
    await click(button(front,1))
    assert.equal(await cells(front).nth(i).getAttribute('aria-pressed'),'true')
    assert((await price()).endsWith('= '+end))
  }
  await change()
  assert.deepEqual(await values(front),[6,1,7,-5])
  assert.equal(await price(),'4000 − 500 = 3500 元/月')
  await change()
  await click(button(front,0))
  await click(cells(front).nth(1))

  const original=[[10,1,2,-4,2,3],[4,-5,-5,5,6,-1],[4,-1]]
  const exactRent=[[10,3,2,0,2,1],[2,1,-1,5,6,-1],[4,1]]
  for(const [i,want] of original.entries()){
    await click(button(back,i))
    assert.deepEqual(await values(back),want)
    await click(back.locator('input'))
    assert.deepEqual(await values(back),exactRent[i])
    await click(back.locator('input'))
    assert.deepEqual(await values(back),want)
  }
  await click(button(back,0))
  assert.match(await selected(back).getAttribute('aria-label'),/面积，月租，1/)
  console.log('1.1 OK: four prices, distance changes, three gradients, cell bounds at 320/390/1280 px.')
}

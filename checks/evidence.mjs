import assert from 'node:assert/strict'
import {records,labels,keep,gold,score,views,seriesFor} from '../src/experiment.js'
assert.deepEqual(records.map(r=>r.seed),[314159,271828,161803])
let checked=0
for(const run of records){
 assert.equal(new Set(run.examples.map(r=>r.prompt)).size,600)
 for(const [i,r] of run.examples.entries()){
  assert.equal(r.prompt,records[0].examples[i].prompt)
  assert.equal(r.gold,gold(+r.prompt.slice(2,4),+r.prompt.slice(5,7)))
 }
 for(const id of Object.keys(labels)){
  const result=run.stages[id]
  const tests=run.examples.map(r=>score(r[id],r.gold))
  for(const name of ['format','trace','answer','exact','reward']){
    const m=tests.reduce((s,x)=>s+Number(x[name]),0)/600
    assert(Math.abs(m-result.test[name])<1e-8,id+' '+name)
  }
  assert.equal(result.gained,run.examples.filter(r=>keep(r,id,'gain')).length)
  assert.equal(result.lost,run.examples.filter(r=>keep(r,id,'loss')).length)
  assert.equal(run.stages.sft.test.correct+result.gained-result.lost,result.test.correct)
  checked+=tests.length
 }
 for(const [view,config] of Object.entries(views)){
  for(const key of config[2].filter(k=>k!=='dashboard')){
   for(const line of seriesFor(view,run,key)){
     assert.equal(line.data.length,11)
     for(const [i,point] of line.data.entries()){
       assert.equal(point.x,line.data[10].x*i/10)
       if(i!==0)assert(Number.isFinite(point.y))
     }
   }
  }
 }
}
assert.equal(score('5/1=065$'+'\n',gold(28,37)).format,false)
assert(Math.abs(score('5/0=065$',gold(28,37)).reward-.8)<1e-12)
console.log('Project diagrams:', checked, 'predictions rescored. All curve fields, inputs and gain/loss counts agree.')

import records from '../projects/tiny-reasoner/figures.json' with {type:'json'}
export { records }
export const labels={pre:'预训练', sft:'全参 SFT', lora:'LoRA', dpo:'DPO', grpo4:'GRPO · 4', grpo8:'GRPO · 8'}
export const tags={lora:'原配置',lora_fast:'学习率 ×10',lora_symbols:'字元增量',lora_symbols_fast:'两项都改'}
export const percent=x=>(100*x).toFixed(2)+'%'
export function score(text,gold){
 const format=/^[0-9]\/[01]=[0-9]{3}\$$/.test(text)&&text.length===8
 const trace=format&&text.slice(0,3)===gold.slice(0,3)
 const answer=format&&text.slice(4,7)===gold.slice(4,7)
 return {format,trace,answer,exact:trace&&answer,reward:format ? .1+.2*trace+.7*answer : 0}
}
export function gold(a,b){
 const low=a%10+b%10
 return String(low%10)+'/'+Math.floor(low/10)+'='+String(a+b).padStart(3,'0')+'$'
}
export function keep(r,stage,kind){
 const x=score(r[stage],r.gold)
 const y=r.sft===r.gold
 switch(kind){
 case 'gain':return x.exact&&!y
 case 'loss':return !x.exact&&y
 case 'bad':return !x.exact
 case 'format':return !x.format
 case 'trace':return !x.trace&&x.answer
 case 'answer':return !x.answer&&x.trace
 case 'both':return !x.exact&&!y
 case 'ok':return x.exact
 default:return true
 }
}
export const metrics={
 exact:['验证全对率',true],ppl:['旧模板 PPL'],dev_ce:['新模板交叉熵'],loss:['训练损失'],
 chosen:['优选 log P'],rejected:['拒选 log P'],gap:['带 β 的间隔'],preference:['间隔为正',true],
 both_down:['双降且间隔变大 · 题'],reward:['训练奖励'],length:['回答长度 · 词'],entropy:['策略熵 · nat'],
 rollout_kl:['采样时 KL · nat'],flat:['组内同分率',true],active_clip:['实际截平率',true]
}
export const views={
 checkpoints:['预训练',['pre'],['ppl','loss','dev_ce','exact']],
 tunechart:['全参和低秩微调',['sft','lora'],['exact','dev_ce','loss','ppl']],
 diagnose:['补充实验 · 仅验证集',Object.keys(tags),['exact','dev_ce','loss']],
 preferences:['DPO 偏好与生成',['dpo'],['pair','gap','both_down','preference','exact','loss']],
 sampling:['GRPO 训练统计',['grpo4','grpo8'],['dashboard','reward','rollout_kl','entropy','length','exact','flat','active_clip','loss']]
}
export function format(k,v){
 if(v==null)return '未记录'
 if(k==='both_down')return String(v)
 return metrics[k]?.[1]?percent(v):String(Number(v.toFixed(5)))
}
export const caption=k=>({pair:'成对对数概率',dashboard:'四项指标'}[k]||metrics[k]?.[0])
export const palette=['var(--green)','var(--blue)','var(--amber)','var(--warning)']
export function seriesFor(view,run,metric){
 const a=view==='diagnose'?run.diagnosis:run.stages
 const keys=metric==='pair'?['chosen','rejected']: [metric]
 const names=view==='diagnose'?tags:labels
 return views[view][1].flatMap((id,i)=>keys.map((key,j)=>({
   label:keys.length===1?names[id]:caption(key),
   color:palette[i+j], key, data:a[id].curve.map(r=>({x:r.step,y:r[key]}))
 })))
}

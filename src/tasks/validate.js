// Distinguish missing/invalid arguments from an incorrect learner implementation.
const n=x=>Number.isFinite(x)&&Math.abs(x)<=1e9
const i=x=>n(x)&&Number.isInteger(x)
const r=(x,fn=n)=>Array.isArray(x)&&x.length>0&&x.length<=128&&x.every(v=>fn(v))
const m=(x,fn=n)=>r(x,v=>r(v,fn)&&v.length===x[0].length)&&x.length*x[0].length<=1800
const dist=x=>r(x,v=>v>=0&&v<=1&&n(v))&&Math.abs(x.reduce((a,b)=>a+b,0)-1)<1e-6
const rules={
 n, i, params:v=>Number.isSafeInteger(v)&&v>=0&&v<=1e12, pos:v=>n(v)&&v>0, count:v=>i(v)&&v>=1&&v<=1e6, bit:v=>v===0||v===1,
 nonneg:v=>n(v)&&v>=0, rate:v=>n(v)&&v>=0&&v<=1, flag:v=>typeof v==='boolean',
 anyints:x=>Array.isArray(x)&&x.length<=128&&x.every(i), optionalrow:x=>Array.isArray(x)&&(!x.length||r(x)), row:r, mat:m, dist, bits:x=>r(x,rules.bit), ints:x=>r(x,i), counts:x=>r(x,rules.count),
 probs:x=>r(x,rules.rate), positive:x=>r(x,rules.pos), ids:x=>r(x,t=>i(t)&&t>=0),
 matrixids:x=>m(x,t=>i(t)&&t>=0), fractions:x=>r(x,t=>n(t)&&t>0&&t<=1)
}
const special={
 activations:(g,v)=>g.length===v.length,
 bp:(x,w,b,v)=>w.length===b.length&&b.length===v.length,
 norm:(x,g)=>x.length===g.length,
 mlp:(m,s)=>m.length===s.length,
 cnn:(x,k)=>x.length>=k.length&&x[0].length>=k[0].length,
 gates:(c,f,i,a,o)=>[i,a,o].every(r=>r.length===f.length)&&a.every(v=>Math.abs(v)<=1),
 axes:(x,g)=>x.length===g.length&&x[0].length*g[0].length<=1200,
 softmax:(z,t)=>t>=0&&t<z.length,
 kl:(p,q)=>p.length===q.length&&q.every(x=>x>0),
 metric:(y,s)=>y.length===s.length,
 trees:(x,y)=>x.length===y.length,
 design:(x,y)=>x>=0&&x<100&&y>=0&&y<100,
 ablation:(a,n)=>a.length===4&&Math.max(...a)<=n,
 alignment:(a,b)=>a.length===b.length,
 debug:(a,b)=>a.length===b.length&&[a,b].every(m=>m[0].length===2&&m.every(row=>row.every(t=>t<=0))),
 interview:(b,g)=>g<=128,
 ppo:(p,a,e)=>p.length===a.length&&e<1&&p.every(t=>t>=0),
 rlhf:(g,b)=>g.length===b.length,
 dpo:(p,r)=>[p,r].every(a=>a.length===2&&a[0]+a[1]<=1+1e-7),
 grpo:r=>r[0].length>=2,
 stability:(s,l,c)=>s.length===l.length&&Math.max(...l)<=c,
 evaluation:(n,c,k)=>n<=10000&&c>=0&&c<=n&&k<=n,
 mdp:(r,d)=>r.length===d.length,
 bellman:(p,r,pi,v)=>r.length===p.length&&p.length===pi.length&&p[0].length===v.length&&p.every(a=>a.every(v=>v>=0)&&a.reduce((s,v)=>s+v,0)<=1+1e-7),
 pg:(p,r,b)=>p.length===r.length&&r.length===b.length,
 gae:(d,c)=>d.length===c.length,
 sft:x=>x.every(v=>v===-100||v>=0),
 amp:(g,s)=>s>=1e-8,
 quant:(x,t,s,k)=>t.length<=16&&Math.max(...x)<t.length&&s.every(v=>v>=0)&&s.length===Math.ceil(x.length/k),
 tokenizer:(x,p,c)=>p.length===2&&c>=0,
 gpt:(ids,g,n)=>n<=48&&Math.max(...ids)<n&&g.length===ids.length&&g[0].length*n<=1600,
 decode:(p,t)=>t>0&&p.every((v,i)=>i===0||v<=p[i-1]),
 cache:(a,b,h)=>a.length===b.length&&h<=32&&h%a.length===0&&h*(a[0].length+b[0].length)<=1600,
 minigpt:(x,t,d)=>Math.ceil(Math.max(0,x.length-t)/d)*t<=900,
 moe:(s,v,k)=>s.length===v.length&&k<=s.length,
 heads:(x,h)=>x[0].length%h===0,
 rope:(x,m,n)=>x.length===2&&Math.abs(m)<=1e4&&Math.abs(n)<=360,
 flash:(x,v)=>x.length===v.length
}
export function checkTask(t,args){
 const kinds=t.types.split(' ')
 if(!Array.isArray(args)||args.length!==kinds.length)return '请按顺序给出 '+kinds.length+' 个参数，最外层用 JSON 数组。'
 for(let i=0;i<args.length;i++){
   if(!rules[kinds[i]]?.(args[i]))return '第 '+(i+1)+' 个参数的类型、范围或形状不符。请对照题目，单轴最多 128 项，矩阵最多 1800 个元素。'
 }
 if(special[t.id]&&!special[t.id](...args))return t.bad||'参数之间的维度或取值关系不符合题目要求。'
 return ''
}

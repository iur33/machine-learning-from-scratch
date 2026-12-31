<script setup>
import {ref,computed,watch} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const ratio=ref(1.5), eps=ref(.2), move=ref(0), method=ref(0)
// The worked example and its test batch use advantages +2 and −2.
const knee=a=>1+Math.sign(a)*eps.value
const atKnee=a=>Math.abs(ratio.value-knee(a))<1e-9
const clipped=a=>a>0?ratio.value>knee(a)+1e-9:ratio.value<knee(a)-1e-9
const factor=a=>clipped(a)?knee(a):ratio.value
const x=r=>36+210*r
const y=(r,a)=>a>0?178-39*a*r:22-39*a*r
const opt=(r,a)=>a>0?Math.min(r,knee(a)):Math.max(r,knee(a))
const fmt=x=>(Math.abs(x)<1e-8?0:x).toFixed(3).replace(/0+$/,'').replace(/\.$/,'')
const roles=[
 ['策略','生成回答，保存旧动作概率。','取出已生成的词，不再抽样。','重算这批动作的概率并更新。'],
 ['参考策略','冻结，保留原来的行为。','给同一回答逐词计分，估算偏离。','不接收这一步的梯度。'],
 ['奖励模型','冻结，等回答生成完整。','对完整回答给出末端得分。','分数作为数据，不和策略一起更新。'],
 ['价值模型','对行动前的状态估值。','用奖励和旧价值估计优势与目标。','用固定回归目标学习新的状态价值。']
]
const stages=['采样','打分','更新']
const methods=[
 ['DPO','固定的偏好对','两条回答','扣掉参考对数比','整句偏好损失','无需在线采样。要确认成对数据覆盖想改善的行为。'],
 ['PPO','当前问题集','旧策略采样','奖励与价值模型','逐词裁剪更新','图示为带奖励模型和评论家的典型 RLHF 方案。'],
 ['GRPO','当前问题集','每题多条回答','按题比较奖励','逐词裁剪更新','结果监督版不单训价值模型。需要足够多的不同回答。']
]
const good=ref(.1),bad=ref(.025),beta=ref(1)
const gap=computed(()=>beta.value*(Math.log(good.value/.2)-Math.log(bad.value/.1)))
const lengths=ref([1,3,2,2]),rewards=ref([1,0,0,0]),normalize=ref(true),avg=ref(0)
const n=ref(5),c=ref(2),k=ref(2)
watch(n,()=>{if(c.value>n.value)c.value=n.value;if(k.value>n.value)k.value=n.value})
const mean=computed(()=>rewards.value.reduce((a,b)=>a+b)/4)
const sd=computed(()=>Math.sqrt(rewards.value.reduce((a,v)=>a+(v-mean.value)**2,0)/4))
const items=computed(()=>rewards.value.map((r,i)=>{
 const adv=(r-mean.value)/(normalize.value?sd.value+1e-6:1)
 const den=[4*lengths.value[i],lengths.value.reduce((a,b)=>a+b),32][avg.value]
 return {adv,weight:adv/den}
}))
const prob=computed(()=>{
 let v=1
 for(let i=0;i<k.value&&v;i++)v*=(n.value-c.value-i)/(n.value-i)
 return 1-v
})
</script>
<template>
<figure v-if="name==='clip'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>PPO 在哪一侧停下</div><button class="mini" @click="ratio=1.5;eps=.2"><Icon name="reset" :size="14"/>复位</button></figcaption>
 <div class="clip-grid">
   <div v-for="a in [2,-2]" :key="a" :class="{flat:clipped(a)}">
     <b>优势 A = {{a}}</b>
     <svg viewBox="0 0 478 214" role="img" :aria-label="a>0?'正优势在上界右侧截平':'负优势在下界左侧截平'">
       <rect :x="x(1-eps)" y="16" :width="420*eps" height="167" fill="var(--tint)"/>
       <path d="M36 16V183H456" fill="none" stroke="var(--line2)" stroke-width="2"/>
       <path :d="'M36 '+y(0,a)+' L456 '+y(2,a)" fill="none" stroke="var(--faint)" stroke-dasharray="7 6" stroke-width="3"/>
       <path :d="'M36 '+y(opt(0,a),a)+' L'+x(knee(a))+' '+y(knee(a),a)+' L456 '+y(opt(2,a),a)" fill="none" stroke="var(--green)" stroke-width="4" stroke-linejoin="round"/>
       <line :x1="x(ratio)" :x2="x(ratio)" y1="15" y2="183" stroke="var(--amber)" stroke-width="2"/>
       <circle :cx="x(ratio)" :cy="y(factor(a),a)" r="8" fill="var(--amber)" stroke="var(--panel)" stroke-width="2"/>
       <text x="36" y="208">0</text><text x="246" y="208">1</text><text x="455" y="208">2</text>
       <text x="15" y="30">{{a>0?'4':'0'}}</text><text x="16" y="183">{{a>0?'0':'−4'}}</text>
     </svg>
     <span>收益 {{fmt(a*factor(a))}} · {{atKnee(a)?'折点':clipped(a)?'斜率 0':'斜率 '+a}}</span>
   </div>
 </div>
 <div class="tf-caption">横轴是新旧概率比，纵轴是最大化的收益。虚线为原收益，实线为取较小值后的结果。浅绿区域是裁剪区间。</div>
 <div class="lab-sliders"><label>概率比 r <b>{{fmt(ratio)}}</b><input type="range" min="0" max="2" step=".01" v-model.number="ratio"></label>
 <label>宽度 ε <b>{{fmt(eps)}}</b><input type="range" min=".05" max=".5" step=".05" v-model.number="eps"></label></div>
 <div class="figure-readout"><strong>区间 [{{fmt(1-eps)}}, {{fmt(1+eps)}}]</strong><span>{{atKnee(2)?'正优势恰在上界折点。':atKnee(-2)?'负优势恰在下界折点。':clipped(2)?'只截平正优势。':clipped(-2)?'只截平负优势。':'两个方向都跟随原收益。'}}</span></div>
</figure>
<figure v-else-if="name==='actors'" class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>这轮谁在更新</div>
   <div class="switcher"><button v-for="(s,i) in stages" :key="s" :aria-pressed="move===i" @click="move=i">{{i+1}} {{s}}</button></div></figcaption>
 <div class="actor-box dotted"><div v-for="(r,i) in roles" :key="i" :class="{active:move===2&&(i===0||i===3)}">
   <b>{{r[0]}}</b><small>{{move===2&&(i===0||i===3)?'更新参数':i===1||i===2?'冻结':'仅记录'}}</small>
   <span>{{r[move+1]}}</span>
 </div></div>
 <div class="figure-readout"><span>{{['旧策略可由采样时保存的逐词对数概率表示。','先构造一批固定目标，再训练策略和价值模型。','这一轮的旧概率保持不动，下次采样再刷新。'][move]}}</span></div>
</figure>
<figure v-else-if="name==='paths'" class="lesson-figure tfig">
 <figcaption><div><Icon name="compass"/>同一个问题，三条训练路径</div>
  <div class="switcher"><button v-for="(r,i) in methods" :key="i" :aria-pressed="method===i" @click="method=i">{{r[0]}}</button></div>
 </figcaption>
 <div class="align-path dotted"><template v-for="(s,i) in methods[method].slice(1,5)" :key="i">
  <Icon v-if="i" name="arrow" :size="16"/><div><small>{{['数据','回答来源','比较依据','策略更新'][i]}}</small><b>{{s}}</b></div>
 </template></div>
 <div class="figure-readout"><span>{{methods[method][5]}}</span></div>
</figure>
<figure v-else-if="name==='margin'" class="lesson-figure tfig">
 <figcaption><div><Icon name="sliders"/>比较优选与拒选的生成概率</div>
   <button class="mini" @click="good=.2;bad=.1;beta=1">回到参考策略</button>
 </figcaption>
 <div class="tf-caption">每行上条是参考策略，下条是当前策略。长度按同一比例表示整条回答的生成概率。</div>
 <div class="pref-chart">
   <template v-for="(score,j) in [good,bad]" :key="j">
     <b>{{j?'拒选':'优选'}}</b>
     <div><i :style="{width:[50,25][j]+'%'}"></i><i :style="{width:250*score+'%'}"></i></div>
     <strong>{{fmt([.2,.1][j])}} → {{fmt(score)}}</strong>
   </template>
 </div>
 <div class="lab-sliders">
  <label>优选概率 <b>{{fmt(good)}}</b><input v-model.number="good" type="range" min=".005" max=".4" step=".005"></label>
  <label>拒选概率 <b>{{fmt(bad)}}</b><input v-model.number="bad" type="range" min=".005" max=".4" step=".005"></label>
  <label>β <b>{{fmt(beta)}}</b><input v-model.number="beta" type="range" min=".1" max="2" step=".1"></label>
 </div>
 <div class="figure-readout"><span>带 β 的间隔 <b>{{fmt(gap)}}</b></span><span>二选一偏好概率 {{fmt(100/(1+Math.exp(-gap)))}}%</span><strong>损失 {{fmt(Math.log1p(Math.exp(-gap)))}}</strong></div>
</figure>
<figure v-else-if="name==='groups'" class="lesson-figure tfig">
 <figcaption><div><Icon name="sliders"/>同题的四条回答</div>
  <button class="mini" @click="rewards=[0,0,0,0]">全部同分</button>
  <button class="mini" @click="lengths=[1,3,2,2];rewards=[1,0,0,0];normalize=true;avg=0"><Icon name="reset" :size="14"/>复位</button>
 </figcaption>
 <div class="group-table">
   <small v-for="v in ['回答','奖励','长度','优势','每词系数']" :key="v">{{v}}</small>
   <template v-for="(item,i) in items" :key="i">
     <b>{{'ABCD'[i]}}</b>
     <select v-model.number="rewards[i]" :aria-label="'回答 '+(i+1)+' 奖励'"><option v-for="v in [0,.1,.3,.5,.8,1]" :key="v" :value="v">{{v}}</option></select>
     <select v-model.number="lengths[i]" :aria-label="'回答 '+(i+1)+' 长度'"><option v-for="v in 8" :key="v" :value="v">{{v}}</option></select>
     <span :class="{pos:item.adv>0,neg:item.adv<0}">{{fmt(item.adv)}}</span><b>{{item.weight.toFixed(4)}}</b>
   </template>
 </div>
 <div class="tf-foot"><label><input type="checkbox" v-model="normalize">除以组内标准差</label>
    <div class="switcher"><button v-for="(s,i) in ['逐回答','逐词元','固定上限 8']" :key="s" :aria-pressed="avg===i" @click="avg=i">{{s}}</button></div>
 </div>
 <div class="figure-readout"><strong>均值 {{fmt(mean)}}　标准差 {{fmt(sd)}}</strong>
  <span>{{sd===0?'组内没有排序信号。':'显示概率比为 1 时，策略收益对每个词的对数概率的系数。'}}</span></div>
</figure>
<figure v-else-if="name==='passk'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>候选池里能抽到正确答案吗</div>
 <button class="mini" @click="n=5;c=2;k=2"><Icon name="reset" :size="14"/>复位</button></figcaption>
 <div class="ball-box dotted"><span v-for="i in n" :key="i" :class="{win:i<=c}">{{i<=c?'✓':'×'}}</span></div>
 <div class="lab-sliders">
   <label>候选数 n <b>{{n}}</b><input v-model.number="n" type="range" min="1" max="24"></label>
   <label>正确数 c <b>{{c}}</b><input v-model.number="c" type="range" min="0" :max="n"></label>
   <label>抽取数 k <b>{{k}}</b><input v-model.number="k" type="range" min="1" :max="n"></label>
 </div>
 <div class="figure-readout"><strong>不放回命中 {{(100*prob).toFixed(2)}}%</strong><span>若按 c/n 独立有放回抽取，命中 {{(100*(1-(1-c/n)**k)).toFixed(2)}}%</span></div>
</figure>
</template>

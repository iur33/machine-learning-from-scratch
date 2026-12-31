<script setup>
import {computed,ref} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const gam=ref(.9),p=ref(.6),path=ref(1)
const qr=computed(()=>-.5+gam.value*2)
const v=computed(()=>1+p.value*(qr.value-1))
const small=x=>(Math.abs(x)<.00001?0:x).toFixed(3).replace(/0+$/,'').replace(/\.$/,'')
const paths=computed(()=>[
 {s:'直接交卷',p:1-p.value,g:1},
 {s:'检查后通过',p:p.value*.75,g:-.5+gam.value*3},
 {s:'检查后出错',p:p.value*.25,g:-.5-gam.value}
])
const lam=ref(.5),cut=ref(0)
const delta=computed(()=>-.5+(cut.value===1?0:gam.value*2)-1)
const tail=computed(()=>cut.value===0?gam.value*lam.value:0)
const adv=computed(()=>delta.value+tail.value)
const base=ref(1.18)
const stats=computed(()=>{
 const a=p.value
 return [[1-a,1,-a],[a,1.3,1-a]].map(([prob,q,d])=>({prob,q,d,g:d*(q-base.value)}))
})
const mean=computed(()=>stats.value.reduce((s,r)=>s+r.prob*r.g,0))
const variance=computed(()=>stats.value.reduce((s,r)=>s+r.prob*(r.g-mean.value)**2,0))
</script>
<template>
<figure class="lesson-figure tfig" v-if="name==='route'||name==='bellman'">
  <figcaption><div><Icon name="compass"/>{{name==='route'?'沿一条路径算回报':'先算动作，再算状态'}}</div>
    <button class="mini" @click="p=.6;gam=.9;path=1"><Icon name="reset" :size="14"/>复位</button>
  </figcaption>
  <div class="route-box dotted" :class="{picked:name==='route'}">
    <svg viewBox="0 0 510 218" role="img" aria-label="起点 S 可以直接交卷拿一分，也可花半分检查，再以四分之三的概率得三分或四分之一的概率扣一分">
      <g fill="none" stroke="currentColor" stroke-width="2">
        <path d="M86 109 C128 109 110 39 172 39 H365" :class="{on:path===0}"/>
        <path d="M86 109 C130 109 118 154 174 154" :class="{on:path!==0}"/>
        <path d="M288 154 C320 154 322 108 365 108" :class="{on:path===1}"/>
        <path d="M288 154 C321 154 322 183 365 183" :class="{on:path===2}"/>
      </g>
      <g v-for="(r,i) of [[8,85,78,48,'起点 S'],[174,130,114,48,'检查 −0.5'],[365,16,136,46,'交卷  +1'],[365,85,136,46,'通过 B  +3'],[365,160,136,46,'出错 C  −1']]" :key="i">
        <rect :x="r[0]" :y="r[1]" :width="r[2]" :height="r[3]" rx="10" :class="{start:i===0,selected:i===path+2||(i===1&&path>0),negative:i===4}"/>
        <text :x="r[0]+r[2]/2" :y="r[1]+r[3]/2+6">{{r[4]}}</text>
      </g>
      <g class="route-num">
        <text x="216" y="27">1 − p = {{small(1-p)}}</text><text x="162" y="112">p = {{small(p)}}</text>
        <text x="314" y="99">0.75</text><text x="313" y="201">0.25</text>
      </g>
    </svg>
  </div>
  <div v-if="name==='route'" class="tf-foot">
    <div class="switcher"><button v-for="(r,i) of paths" :key="i" :aria-pressed="path===i" @click="path=i">{{r.s}}</button></div>
    <span>路径概率 <b>{{small(paths[path].p)}}</b></span>
  </div>
  <div v-else class="tf-foot">
    <span>Q 交卷　<b>1</b></span><span>Q 检查　<b>{{small(qr)}}</b></span><span>贪心　<b>{{Math.abs(qr-1)<1e-6?'并列':qr>1?'检查':'交卷'}}</b></span>
  </div>
  <div class="lab-sliders">
    <label>检查概率 p <b>{{small(p)}}</b><input type="range" min="0" max="1" step=".05" v-model.number="p"></label>
    <label>折扣 γ <b>{{small(gam)}}</b><input type="range" min="0" max="1" step=".05" v-model.number="gam"></label>
  </div>
  <div class="figure-readout">
    <strong v-if="name==='route'">此路径 G₀ = {{small(paths[path].g)}}</strong>
    <strong v-else>最优价值 {{small(Math.max(qr,1))}}</strong>
    <span>当前策略的期望回报 <b>{{small(v)}}</b></span>
  </div>
</figure>
<figure v-else-if="name==='gae'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>递推能跨过这一步吗</div><div class="switcher">
    <button v-for="(s,i) in ['正常继续','真正终止','外部截断']" :key="i" :aria-pressed="cut===i" @click="cut=i">{{s}}</button>
  </div></figcaption>
  <div class="carry-grid dotted">
    <div><small>当前残差 δ₀</small><b>{{small(delta)}}</b><span>−0.5 {{cut===1?'+ 0':'+ γ × 2'}} − 1</span></div>
    <span>+</span>
    <div :class="{cut}"><small>后一步贡献</small><b>{{small(tail)}}</b><span>{{cut===0?'γ × λ × 1':'递推切断'}}</span></div>
    <span>=</span>
    <div class="result"><small>优势 A₀</small><b>{{small(adv)}}</b><span>未标准化</span></div>
  </div>
  <div class="lab-sliders">
    <label>折扣 γ <b>{{small(gam)}}</b><input v-model.number="gam" type="range" min="0" max="1" step=".05"></label>
    <label>系数 λ <b>{{small(lam)}}</b><input v-model.number="lam" type="range" min="0" max="1" step=".05" :disabled="cut!==0"></label>
  </div>
  <div class="figure-readout"><strong>价值目标 {{small(adv+1)}}</strong>
    <span>{{['后继仍属本回合，保留续值和残差。','任务结束，后面两项都不取。','保留重置前的后继估计，不能借下一局的奖励。'][cut]}}</span>
  </div>
</figure>
<figure v-else-if="name==='bandit'" class="lesson-figure tfig">
  <figcaption><div><Icon name="progress"/>基线会改变平均方向吗</div>
    <button class="mini" @click="base=1+.3*p">用当前状态价值</button>
  </figcaption>
  <div class="bandit-map">
    <template v-for="h in ['动作','概率','q − b','对数概率导数','单次估计']" :key="h"><small>{{h}}</small></template>
    <template v-for="(r,i) in stats" :key="i">
      <b>{{i?'检查':'交卷'}}</b><span>{{small(r.prob)}}</span><span>{{small(r.q-base)}}</span><span>{{small(r.d)}}</span>
      <strong :class="{neg:r.g<0}">{{small(r.g)}}</strong>
    </template>
  </div>
  <div class="lab-sliders">
    <label>检查概率 p <b>{{small(p)}}</b><input v-model.number="p" type="range" min=".05" max=".95" step=".05"></label>
    <label>基线 b <b>{{small(base)}}</b><input v-model.number="base" type="range" min="0" max="2" step=".005"></label>
  </div>
  <div class="figure-readout"><strong>期望梯度 {{mean.toFixed(5)}}</strong><span>抽动作产生的方差 {{variance.toFixed(6)}}</span></div>
</figure>
</template>

<script setup>
import {computed,ref} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const wrong=ref(false), chosen=ref(5)
const split=(h,t,j)=>wrong.value?h*4+t*2+j+1:t*4+h*2+j+1
const left=ref(true),keyOnly=ref(false),past=ref(0)
const tokens=computed(()=>left.value?['填充','我','喜欢','它']:['我','喜欢','它','填充'])
const positions=computed(()=>tokens.value.map((_,i)=>i))
const rows=computed(()=>positions.value.slice(past.value))
const keep=(i,j)=>j<=i&&tokens.value[j]!=='填充'&&(keyOnly.value||tokens.value[i]!=='填充')
const empty=i=>!positions.value.some(j=>keep(i,j))
const m=ref(2),n=ref(1),deg=ref(90)
const phi=computed(()=>m.value*deg.value),psi=computed(()=>n.value*deg.value+90)
const rad=d=>d*Math.PI/180
const score=computed(()=>Math.cos(rad(phi.value-psi.value)))
function together(){m.value++;n.value++}
const vectors=computed(()=>[phi.value,psi.value].map((angle,i)=>({
  name:i===0?'Q':'K',angle:angle-(i===0?0:90),x:Math.cos(rad(angle)),y:Math.sin(rad(angle)),
  color:i===0?'var(--blue)':'var(--green)',len:i===0?89:65
})))
const num=x=>Math.abs(x)<.00005?'0.00':x.toFixed(2)
const post=ref(false)
const signals=computed(()=>post.value?
 [['输入 X','自注意力','加回 X','归一化','U'],['中间值 U','前馈层','加回 U','归一化','输出']]:
 [['输入 X','归一化','自注意力','加回 X','U'],['中间值 U','归一化','前馈层','加回 U','输出']])
const step=ref(1)
const parts=[[1000,2],[1001,4],[999,8],[1003,1]]
const log=computed(()=>{
 let max=-Infinity,den=0,value=0
 return parts.map(([s,v],i)=>{
  const next=Math.max(s,max),r=Math.exp(max-next),w=Math.exp(s-next)
  value=value*r+w*v;den=den*r+w;max=next
  return {i,s,v,max,r,den,value,out:value/den}
 })
})
const item=computed(()=>log.value[step.value-1])
</script>
<template>
<figure v-if="name==='split'" class="lesson-figure tfig">
  <figcaption><div><Icon name="matrix"/>一个特征去了哪里</div><div class="switcher"><button :aria-pressed="!wrong" @click="wrong=false">拆分再换轴</button><button :aria-pressed="wrong" @click="wrong=true">直接重排</button></div></figcaption>
  <div class="tf-split dotted">
    <div>
      <b>输入 · 2 个词</b>
      <div v-for="t in [0,1]" :key="t" class="number-row">
        <button v-for="x in [1,2,3,4]" :key="x" :class="{chosen:chosen===4*t+x,alt:t}" @click="chosen=4*t+x">{{4*t+x}}</button>
      </div>
    </div>
    <Icon name="arrow"/>
    <div class="tf-heads">
      <div v-for="h in [0,1]" :key="h"><b>头 {{h}}</b>
        <div v-for="t in [0,1]" :key="t" class="number-row">
          <button v-for="j in [0,1]" :key="j" :class="{chosen:chosen===split(h,t,j),alt:split(h,t,j)>4}" @click="chosen=split(h,t,j)">{{split(h,t,j)}}</button>
        </div>
      </div>
    </div>
  </div>
  <div class="figure-readout" aria-live="polite"><strong>{{chosen}} → 头 {{Math.floor((chosen-1)/(wrong?4:2))%2}}，位置 {{Math.floor((chosen-1)/(wrong?2:4))%2}}</strong>
    <span>{{wrong?'形状仍为 [2,2,2]，词元已混在一起':'每个头的两行来自两个不同的词'}}</span></div>
</figure>
<figure v-else-if="name==='visibility'" class="lesson-figure tfig">
  <figcaption><div><Icon name="matrix"/>哪些词可以被读到</div><div class="switcher"><button :aria-pressed="left" @click="left=true">左填充</button><button :aria-pressed="!left" @click="left=false">右填充</button></div></figcaption>
  <div class="visibility">
    <small>查询 ↓　键 →</small><b v-for="(w,j) in tokens" :key="j">{{w}}</b>
    <template v-for="i in rows" :key="i">
      <b :class="{empty:empty(i)}">{{tokens[i]}}<small v-if="empty(i)"> · 空行</small></b>
      <span v-for="j in positions" :key="j" :class="{yes:keep(i,j),empty:empty(i)}">{{keep(i,j)?'1':'0'}}</span>
    </template>
  </div>
  <div class="tf-foot">
    <label><input type="checkbox" v-model="keyOnly">仅挡键</label>
    <label>已缓存 <select v-model.number="past"><option v-for="c in [0,1,2,3]" :key="c" :value="c">{{c}}</option></select> 个位置</label>
    <b>允许矩阵 {{rows.length}} × 4</b>
  </div>
</figure>
<figure v-else-if="name==='rope'" class="lesson-figure tfig">
  <figcaption><div><Icon name="sliders"/>旋转后再做点积</div><button class="mini" @click="m=2;n=1;deg=90"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="tf-rotate dotted">
    <svg viewBox="0 0 240 240" role="img" aria-label="蓝色为查询，绿色为键，箭头长度错开以显示重合状态">
      <circle cx="120" cy="120" r="89" fill="none" stroke="var(--line2)" stroke-dasharray="3 4"/>
      <path d="M10 120H230 M120 10V230" stroke="var(--line2)"/>
      <g v-for="v in vectors" :key="v.name">
        <g :transform="'translate(120 120) rotate('+Math.atan2(-v.y,v.x)*180/Math.PI+')'">
          <path :d="'M0 0H'+v.len" :stroke="v.color" stroke-width="4" stroke-linecap="round"/>
          <path :d="'M'+(v.len-6)+' -6l13 6 -13 6Z'" :fill="v.color"/>
        </g>
      </g>
      <circle cx="120" cy="120" r="3" fill="var(--ink)"/>
    </svg>
    <div class="tf-controls">
      <label>查询位置 m <strong>{{m}}</strong><input type="range" aria-label="查询位置" min="0" max="12" v-model.number="m"></label>
      <label>键位置 n <strong>{{n}}</strong><input type="range" aria-label="键位置" min="0" max="12" v-model.number="n"></label>
      <label>每步转角 <strong>{{deg}}°</strong><input type="range" min="0" max="180" step="5" v-model.number="deg"></label>
      <button class="mini" @click="together" :disabled="m===12||n===12">两个位置同时 +1 <Icon name="arrow" :size="16"/></button>
    </div>
  </div>
  <div class="tf-foot" aria-live="polite">
    <b v-for="v in vectors" :key="v.name" :style="{color:v.color}">{{v.name}} ({{num(v.x)}}, {{num(v.y)}})</b>
    <span>n − m = {{n-m}}</span><strong>内积 {{num(score)}}</strong>
  </div>
  <div class="tf-caption">初始 Q = (1, 0)，K = (0, 1)。两者均为单位向量，箭头错开长度以显示重叠。这里只演示位置，未施加掩码。</div>
</figure>
<figure v-else-if="name==='residual'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>两条残差路径</div><div class="switcher"><button :aria-pressed="!post" @click="post=false">Pre-Norm</button><button :aria-pressed="post" @click="post=true">Post-Norm</button></div></figcaption>
  <div class="tf-blocks dotted">
    <div v-for="(s,j) of signals" :key="j">
      <svg viewBox="0 0 500 41" preserveAspectRatio="none" aria-hidden="true"><path :d="post?'M50 41V6H250V39':'M50 41V6H350V39'" stroke="var(--green)" stroke-width="1.6" vector-effect="non-scaling-stroke" fill="none"/><path :transform="'translate('+(post?250:350)+' 36)'" d="M-6 -5L0 5L6 -5" fill="var(--green)"/></svg>
      <div class="tf-flow"><div v-for="(v,i) of s" :key="i" :class="{norm:v==='归一化',sum:v.includes('加回')}">{{v}}</div></div>
    </div>
  </div>
  <div class="figure-readout"><span>{{post?'每次相加后的结果都要经过归一化。':'绿色路径直接接回原输入，归一化只改变子层读到的值。'}}</span></div>
</figure>
<figure v-else-if="name==='flash'" class="lesson-figure tfig">
  <figcaption><div><Icon name="sliders"/>只保留三个累计量</div><button class="mini" @click="step=1">从头开始</button></figcaption>
  <div class="tf-scores">
    <button v-for="e in log" :key="e.i" :class="{seen:e.i<step,current:e.i===step-1}" @click="step=e.i+1"><small>第 {{e.i+1}} 项</small><b>{{e.s}}</b>值 {{e.v}}</button>
  </div>
  <div class="tf-foot"><span>最大值 m <b>{{item.max}}</b></span><span>分母 ℓ <b>{{item.den.toFixed(4)}}</b></span><span>分子 u <b>{{item.value.toFixed(4)}}</b></span></div>
  <div class="figure-readout"><span>旧贡献 × {{item.r.toFixed(4)}}</span><strong>输出 {{item.out.toFixed(4)}}</strong><button class="mini" @click="step=step%4+1">{{step===4?'重新开始':'读下一项'}} <Icon name="arrow" :size="15"/></button></div>
</figure>
</template>

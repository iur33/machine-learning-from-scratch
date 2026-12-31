<script setup>
import {ref,computed} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const stage=ref(0)
const vocab={97:'a',98:'b',256:'ab',257:'aba',258:'abab'}
const lines=[[[97,98,97,98],[97,98,97]],[[256,256],[256,97]],[[256,256],[257]],[[258],[257]]]
const changes=['ab 出现 3 次，ba 出现 2 次。','两个候选都出现 1 次，按编号对取较小的 (256, 97)。','第一行的 (256, 256) 还可合并。','每个片段只剩一个词元，不跨边界合并。']
const scale=ref(1),k=ref(4),p=ref(.85)
function prob(a){
 const max=Math.max(...a),ex=a.map(t=>Math.exp(t-max)),s=ex.reduce((x,y)=>x+y,0)
 return ex.map(t=>t/s)
}
const initial=computed(()=>prob([Math.log(6),Math.log(2),0,0].map(x=>x/scale.value)))
const partial=computed(()=>initial.value.map((a,i)=>i<k.value?a/initial.value.slice(0,k.value).reduce((s,v)=>s+v,0):0))
const final=computed(()=>{
 const keep=partial.value.map((v,i,a)=>a.slice(0,i).reduce((x,y)=>x+y,0)+1e-12<p.value?v:0)
 const mass=keep.reduce((s,v)=>s+v,0)
 return keep.map(v=>v/mass)
})
const cacheStep=ref(0),heads=ref(2)
const seen=computed(()=>3+cacheStep.value)
const count=computed(()=>cacheStep.value===0?3:1)
const sc=ref(-1),experts=ref(2)
const route=computed(()=>{
 let scores=[0,Math.log(3),sc.value]
 let ids=[0,1,2].sort((i,j)=>scores[j]-scores[i]||i-j).slice(0,experts.value)
 let weights=prob(ids.map(i=>scores[i]))
 return scores.map((s,i)=>({s,weight:weights[ids.indexOf(i)]||0,v:[2,6,100][i]}))
})
const amount=computed(()=>route.value.reduce((a,r)=>a+r.weight*r.v,0))
const pc=v=>(100*v).toFixed(1)+'%'
</script>
<template>
<figure class="lesson-figure tfig" v-if="name==='bpe'">
  <figcaption><div><Icon name="layers"/>训练一份小词表</div><div class="switcher">
    <button v-for="i in [0,1,2,3]" :key="i" :aria-pressed="stage===i" @click="stage=i">{{i===0?'原始':'第 '+i+' 轮'}}</button></div>
  </figcaption>
  <div class="bpe-chart dotted">
    <div v-for="(row,i) in lines[stage]" :key="i"><small>片段 {{i+1}}</small>
      <b v-for="(code,j) of row" :key="j" :class="{new:code>=256,latest:code===255+stage}" :style="{'--len':vocab[code].length}">{{vocab[code]}}<small>{{code}}</small></b>
    </div>
  </div>
  <div class="figure-readout" aria-live="polite"><strong>共 {{lines[stage].flat().length}} 个词元</strong><span>{{changes[stage]}}</span></div>
</figure>
<figure v-else-if="name==='decode'" class="lesson-figure tfig">
  <figcaption><div><Icon name="sliders"/>下一词的候选范围</div><button class="mini" @click="scale=1;k=4;p=.85"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="lm-probs">
    <small>词</small><b>温度调整后</b><b>Top-k 后</b><b>Top-p 后</b>
    <template v-for="(label,i) in ['A','B','C','D']" :key="i">
      <b>{{label}}</b>
      <div v-for="(val,j) of [initial[i],partial[i],final[i]]" :key="j" :class="{empty:val===0,final:j===2}"><i :style="{width:pc(val)}"></i><span>{{val===0?'移除':pc(val)}}</span></div>
    </template>
  </div>
  <div class="lab-sliders">
    <label>温度 <b>{{scale.toFixed(2)}}</b><input type="range" min=".25" max="2.5" step=".05" v-model.number="scale"></label>
    <label>Top-k <b>{{k}}</b><input type="range" min="1" max="4" v-model.number="k"></label>
    <label>Top-p <b>{{p.toFixed(2)}}</b><input type="range" min=".05" max="1" step=".05" v-model.number="p"></label>
  </div>
  <div class="figure-readout"><span>从左往右计算，每轮保留后重新归一化。</span><strong>最终 {{final.filter(v=>v>0).length}} 个候选</strong></div>
</figure>
<figure v-else-if="name==='cache'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>追踪每一层的键与值</div>
    <div class="switcher"><button v-for="(t,i) in ['预填充','解码 1','解码 2']" :key="i" :aria-pressed="cacheStep===i" @click="cacheStep=i">{{t}}</button></div>
  </figcaption>
  <div class="cache-map dotted">
    <template v-for="(t,i) in ['本次输入','保留键 K','保留值 V']" :key="i">
      <b>{{t}}</b>
      <span v-for="(token,j) in ['A','B','C','D','E']" :key="token" :class="{old:i&&j<seen-count,fresh:j>=seen-count&&j<seen}">{{j>=seen||(!i&&j<seen-count)?'·':token}}</span>
    </template>
  </div>
  <div class="tf-foot"><span><b>绿色</b> 本次加入　<span style="color:var(--blue)">蓝色</span> 已有缓存</span><span>查询 × 键　<b>{{count}} × {{seen}}</b></span>
    <span>预测 <b>{{'ABCDEF'[seen]}}</b></span></div>
  <div class="figure-readout"><label>4 个查询头，KV 头数 <select v-model.number="heads"><option v-for="h in [1,2,4]" :key="h" :value="h">{{h}}</option></select></label>
    <strong>每层 {{2*seen*heads*8*2}} 字节</strong><span>单样本，头宽 8，每元素 2 字节。</span>
  </div>
</figure>
<figure v-else-if="name==='moe'" class="lesson-figure tfig">
  <figcaption><div><Icon name="compass"/>把一个词送给专家</div><div class="switcher"><button v-for="h in [1,2,3]" :key="h" :aria-pressed="experts===h" @click="experts=h">选 {{h}} 个</button></div></figcaption>
  <div class="expert-box dotted">
    <div v-for="(r,i) of route" :key="i" :class="{on:r.weight>0}">
      <small>专家 {{i}}</small>
      <b>输出 {{r.v}}</b><small>分数 {{r.s.toFixed(2)}}</small>
      <strong>{{r.weight>0?pc(r.weight):'未入选'}}</strong>
    </div>
  </div>
  <div class="figure-readout">
    <label class="score-change">专家 2 的分数 <input type="range" min="-2" max="2" step=".05" v-model.number="sc"> {{sc.toFixed(2)}}</label>
    <strong>加权输出 {{amount.toFixed(3)}}</strong>
  </div>
</figure>
</template>

<script setup>
import {computed,ref} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const only=ref(false), eos=ref(true), inspect=ref(2)
const toks=['问₁','答','北','止','问₂','答','京','止','补']
const supervised=j=>[2,3,6,7].includes(j)&&(!only.value||j>4)&&(eos.value||j%2===0)
function setLast(v){
 if(v===only.value)return
 only.value=v
 // Follow the first supervised token in the active answer.
 inspect.value=v?6:2
}
const fmt=n=>Number(n.toPrecision(6)).toString()
const power=ref(11)
const formats=[{n:'FP32',m:23},{n:'FP16',m:10},{n:'BF16',m:7}]
const orig=computed(()=>1+2**(-power.value))
const rounded=b=>power.value>b?1:orig.value
const outlier=ref(5), parts=ref(2)
const table=[-1,-.5,0,.5,1]
const reconst=computed(()=>{
 const vs=[.2,.4,.6,1,0,-1,2,outlier.value]
 const n=8/parts.value
 return vs.map((v,i)=>{
  const start=Math.floor(i/n)*n
  const scale=Math.max(...vs.slice(start,start+n).map(Math.abs))
  let best=table.reduce((b,c)=>Math.abs(c*scale-v)+1e-12<Math.abs(b*scale-v)?c:b,table[0])
  return {v,scale,code:table.indexOf(best),rx:best*scale,head:i===start}
 })
})
const rank=ref(8),mode=ref(0),bytes=ref(12),seq=ref(2048),kv=ref(8),bs=ref(1),size=ref(7)
const a=computed(()=>size.value===7?[32,4096,11008]:[40,5120,13824])
const adapter=computed(()=>{
 const [l,d,h]=a.value,u=kv.value*128
 return rank.value*l*((3*d+u)*(mode.value===0?1:2)+(mode.value===2?3*(d+h):0))
})
const giga=x=>x/1e9
const alloc=computed(()=>[
 ['全参数',0,size.value*bytes.value],
 ['LoRA',size.value*2,giga(adapter.value)*bytes.value],
 ['四位基座',size.value*.5,giga(adapter.value)*bytes.value]
])
const cache=computed(()=>2*bs.value*a.value[0]*seq.value*kv.value*128*2/2**30)
</script>
<template>
<figure v-if="name==='shift'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>谁在预测下一个词</div><div class="switcher">
   <button v-for="(s,i) in ['全部回答','仅末轮']" :key="s" :aria-pressed="only===!!i" @click="setLast(!!i)">{{s}}</button>
  </div></figcaption>
  <div class="shift-board dotted">
    <div v-for="(t,j) in toks" :key="j" :class="{picked:inspect===j,prod:inspect-1===j}">
      <small>{{j}}</small><button :class="{target:supervised(j),ask:j===0||j===4}" @click="inspect=j" :aria-label="'检查位置 '+j+' 的词 '+t" :aria-pressed="inspect===j">{{t}}</button>
      <i :class="{bright:inspect===j+1}" v-if="supervised(j+1)">↗</i><i v-else></i>
      <span :class="{target:supervised(j+1)}">{{supervised(j+1)?toks[j+1]:'·'}}</span>
    </div>
  </div>
  <div class="tf-foot"><span>从 0 编号。选上排的目标词，往左一列找预测它的分数。下排的点表示忽略。</span><label><input type="checkbox" v-model="eos">学习结束符「止」</label></div>
  <div class="figure-readout" aria-live="polite"><strong>{{toks.filter((_,j)=>supervised(j)).length}} 个计分目标</strong>
    <span v-if="supervised(inspect)">位置 {{inspect-1}}「{{toks[inspect-1]}}」的分数 → 位置 {{inspect}}「{{toks[inspect]}}」</span>
    <span v-else>位置 {{inspect}}「{{toks[inspect]}}」不作目标{{supervised(inspect+1)?'，但这里的分数要预测「'+toks[inspect+1]+'」。':'。'}}</span>
  </div>
</figure>
<figure v-else-if="name==='precision'" class="lesson-figure tfig">
  <figcaption><div><Icon name="sliders"/>在 1 上加一个小数</div><button class="mini" @click="power=11"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="float-grid dotted">
    <div v-for="f in formats" :key="f.n" :class="{drop:power>f.m}"><b>{{f.n}}</b>
      <small>{{f.m}} 位尾数字段</small>
      <strong :title="String(rounded(f.m))">{{power>f.m?'1':'1 + 2'}}<sup v-if="power<=f.m">−{{power}}</sup></strong>
      <span>{{power>f.m?'增量舍去':'增量保留'}}</span>
    </div>
  </div>
  <div class="lab-sliders">
    <label>指数 k <b>{{power}}</b><input v-model.number="power" type="range" min="4" max="25"></label>
  </div>
  <div class="figure-readout"><strong>1 + 2<sup>−{{power}}</sup> ≈ {{orig.toFixed(9)}}</strong><span>一次舍入，正中间取偶数。</span></div>
</figure>
<figure v-else-if="name==='quant'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>离群值影响了谁</div><div class="switcher">
   <button v-for="p in [1,2,4]" :key="p" :aria-pressed="parts===p" @click="parts=p">{{p}} 块</button>
  </div></figcaption>
  <div class="qm-wrap"><div class="quant-map">
    <template v-for="(s,k) of ['原值','尺度','索引','还原']" :key="s">
      <small>{{s}}</small><span v-for="(r,j) of reconst" :key="j" :class="{head:r.head,error:k===3&&Math.abs(r.v-r.rx)>1e-7}">
        {{fmt([r.v,r.scale,r.code,r.rx][k])}}</span>
    </template>
  </div></div>
  <div class="tf-foot"><span>码表 −1、−0.5、0、0.5、1　并列取前</span><span>教学用 5 档</span></div>
  <div class="lab-sliders"><label>最后一个权重 <b>{{outlier}}</b><input type="range" v-model.number="outlier" min="2" max="16"></label></div>
  <div class="figure-readout"><strong>均方误差 {{(reconst.reduce((s,r)=>s+(r.rx-r.v)**2,0)/8).toFixed(4)}}</strong><span>橙色标出无法精确还原的权重。</span></div>
</figure>
<figure v-else-if="name==='memory'" class="lesson-figure tfig">
  <figcaption><div><Icon name="layers"/>参数账本</div><div class="switcher">
    <button v-for="s in [7,13]" :key="s" :aria-pressed="size===s" @click="if(kv>8)kv=s===7?32:40;size=s">{{s}}B</button>
  </div></figcaption>
  <div class="sys-form">
    <label>目标层<select v-model.number="mode"><option :value="0">Q、V</option><option :value="1">Q、K、V、O</option><option :value="2">四投影与 FFN</option></select></label>
    <label>秩<select v-model.number="rank"><option v-for="r in [4,8,16,32,64,128]" :key="r">{{r}}</option></select></label>
    <label>状态 / 可训练参数<select v-model.number="bytes"><option :value="12">12 B</option><option :value="16">16 B</option></select></label>
    <label>KV 头数<select v-model.number="kv"><option v-for="h in [1,4,8,a[1]/128]" :key="h">{{h}}</option></select></label>
  </div>
  <div class="alloc">
    <div v-for="[t,f,u] of alloc" :key="t">
      <span>{{t}}</span><div><i :style="{width:100*f/alloc[0][2]+'%'}"></i><b :style="{width:100*u/alloc[0][2]+'%'}"></b></div>
      <strong>{{(f+u).toFixed(3)}} GB</strong>
    </div>
    <div class="sys-legend"><span>冻结权重</span><span>可训练状态</span><span>适配器 {{adapter.toLocaleString()}} 个参数</span></div>
  </div>
  <div class="tf-caption">假设 {{a[0]}} 层、宽 {{a[1]}}、前馈宽 {{a[2]}}、头宽 128。基座总量按标称值固定。四位仅算索引，三项均未计临时张量。</div>
  <div class="lab-sliders"><label>推理批量 <b>{{bs}}</b><input type="range" min="1" max="32" v-model.number="bs"></label>
    <label>缓存长度 <b>{{seq}}</b><input type="range" min="512" max="16384" step="512" v-model.number="seq"></label></div>
  <div class="figure-readout"><strong>BF16 缓存 {{cache.toFixed(3)}} GiB</strong><span>单列推理开销，不与训练状态相加。</span></div>
</figure>
</template>

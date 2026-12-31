<script setup>
import {computed,ref,watch} from 'vue'
import {records,labels,views,keep,score,caption,percent,gold} from '../experiment'
import ExperimentChart from './ExperimentChart.vue'
import Icon from './Icon.vue'
import {download} from '../notebook'
const props=defineProps({name:String})
const si=ref(0)
const active=computed(()=>records[si.value])
const stage=ref('grpo4'),kind=ref('loss'),query=ref(''),at=ref(0)
const filtered=computed(()=>active.value.examples.filter(r=>keep(r,stage.value,kind.value)&&r.prompt.includes(query.value.trim())))
const selected=computed(()=>filtered.value[at.value])
const summary=computed(()=>active.value.stages[stage.value])
watch([si,stage,kind,query],()=>{at.value=0})
const kinds={loss:'原本答对，后来答错',gain:'原本答错，后来答对',both:'两边都错',bad:'当前分支所有错误',format:'格式不合格',answer:'步骤对，结果错',trace:'结果对，步骤错',ok:'当前分支全部正确',all:'所有题'}
const input=ref('5/0=065$'),one=ref(28),two=ref(37)
const number=n=>String(n).padStart(2,'0')
const checkGold=computed(()=>gold(one.value,two.value))
const rated=computed(()=>score(input.value,checkGold.value))
function describe(text,target){
 const s=score(text,target)
 return !s.format?'格式错':s.exact?'全对':s.answer?'步骤错':s.trace?'结果错':'两项错'
}
const frame=computed(()=>views[props.name])
const metric=ref(frame.value?.[2][0])
const numbers=computed(()=>metric.value==='dashboard'?['reward','rollout_kl','entropy','length']:[metric.value])
const idx=ref(10)
const curves=computed(()=>frame.value?frame.value[1].map(k=>[k,(props.name==='diagnose'?active.value.diagnosis:active.value.stages)[k].curve]):[])
function exportData(){
 const header={seed:active.value.seed,view:props.name}
 const result=props.name==='results'
 const record=result?{...header,split:'test',stage:stage.value,kind:kind.value,
   query:query.value.trim(),total:filtered.value.length,predictions:filtered.value}:
   {...header,split:'train+dev',series:Object.fromEntries(curves.value)}
 const name=result?'results-'+stage.value+'-'+kind.value:props.name
 download(JSON.stringify(record,null,2),name+'-'+active.value.seed+'.json','application/json')
}
</script>
<template>
<figure v-if="name==='workflow'" class="lesson-figure tfig">
  <figcaption><div><Icon name="terminal"/>先试一次判分器</div><button class="mini" @click="one=28;two=37;input='5/0=065$'"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="arithmetic-map dotted">
    <div><small>旧格式训练串</small><code>^{{number(one)}}+{{number(two)}}={{checkGold.slice(4)}}</code></div>
    <div><small>新任务的提示</small><code>^?{{number(one)}}+{{number(two)}}:</code></div>
    <div><small>标准回答</small><code>{{checkGold}}</code></div>
  </div>
  <div class="lab-sliders">
    <label>第一个数 <b>{{one}}</b><input type="range" min="0" max="99" v-model.number="one"></label>
    <label>第二个数 <b>{{two}}</b><input type="range" min="0" max="99" v-model.number="two"></label>
  </div>
  <div class="experiment-input">
    <label>你的回答 <input type="text" spellcheck="false" maxlength="30" v-model="input"></label>
    <button class="mini" @click="input=checkGold">填入标准回答</button>
  </div>
  <div class="tf-foot"><span v-for="([key,t,w]) of [['format','格式',.1],['trace','步骤',.2],['answer','结果',.7]]" :key="key">{{t}} <b :style="{color:rated[key]?'var(--green)':'var(--warning)'}">{{rated[key]?'+'+w:'0'}}</b></span></div>
  <div class="figure-readout" aria-live="polite"><strong>奖励 {{rated.reward.toFixed(1)}} / 1.0</strong><span>严格全对 {{rated.exact?'1':'0'}}　{{describe(input,checkGold)}}</span></div>
</figure>
<figure v-else-if="name==='results'" class="lesson-figure tfig browse-case">
  <figcaption><div><Icon name="search"/>逐题检查测试输出</div><button class="mini" @click="exportData" :disabled="!filtered.length"><Icon name="download" :size="15"/>导出筛选结果</button></figcaption>
  <div class="sys-form">
    <label>训练种子<select v-model.number="si"><option v-for="(r,i) in records" :value="i" :key="i">{{r.seed}}</option></select></label>
    <label>对比 SFT<select v-model="stage"><option v-for="id in ['pre','lora','dpo','grpo4','grpo8']" :key="id" :value="id">{{labels[id]}}</option></select></label>
    <label>筛选<select v-model="kind"><option v-for="(t,key) in kinds" :value="key" :key="key">{{t}}</option></select></label>
    <label>查算式<input type="text" v-model="query" maxlength="10" placeholder="例如 65+19"></label>
  </div>
  <div class="tf-foot"><span>全部 600 题中 <b>{{summary.test.correct}}</b> 道全对</span><span>改对 <b>{{summary.gained}}</b>　改错 <b style="color:var(--warning)">{{summary.lost}}</b></span></div>
  <template v-if="selected">
    <div class="probe-top"><span>提示 <code>{{selected.prompt}}</code></span><span>标准 <code>{{selected.gold}}</code></span></div>
    <div class="probe-output">
      <template v-for="(title,id) in labels" :key="id">
        <b :class="{picked:id===stage||id==='sft'}">{{title}}</b>
        <code>{{selected[id]}}</code>
        <span :class="{success:selected[id]===selected.gold}">{{describe(selected[id],selected.gold)}}</span>
        <small>{{score(selected[id],selected.gold).reward.toFixed(1)}} 分</small>
      </template>
    </div>
  </template>
  <div v-else class="probe-top">没有符合条件的题。<button class="mini" @click="query='';kind='all'">查看全部</button></div>
  <div class="figure-readout">
    <span>{{filtered.length?'筛选内 '+(at+1)+' / '+filtered.length:'0 道命中'}}</span>
    <button class="mini" :disabled="at<=0" @click="at--">上一题</button>
    <button class="mini" :disabled="at>=filtered.length-1" @click="at++">下一题</button>
  </div>
</figure>
<figure v-else class="lesson-figure tfig exp-figure">
  <figcaption><div><Icon name="progress"/>{{frame[0]}}</div>
    <button class="mini" @click="exportData"><Icon name="download" :size="14"/>导出曲线</button>
  </figcaption>
  <div class="exp-bar">
   <label>种子<select v-model.number="si"><option v-for="(r,i) in records" :value="i" :key="i">{{r.seed}}</option></select></label>
   <label>指标<select v-model="metric"><option v-for="k in frame[2]" :key="k" :value="k">{{caption(k)}}</option></select></label>
  </div>
  <div class="exp-charts" :class="{multiple:numbers.length>1}">
    <ExperimentChart v-for="key in numbers" :key="key" :view="name" :run="active" :metric="key" :idx="idx" :mini="numbers.length>1" @move="n=>idx=n"/>
  </div>
  <div class="exp-bar scroll-bar"><label>查看步数<input aria-label="选择训练记录" type="range" v-model.number="idx" min="0" max="10" step="1"><b>{{curves[0][1][idx].step}}</b></label></div>
  <div class="figure-readout">
    <span v-if="name==='checkpoints'">旧模板 PPL 使用所有可预测位置。新模板只计回答。<br>缓存探针的贪心词元一致，最大分数差 {{active.cache.max_logit_diff.toExponential(2)}}。</span>
    <span v-else-if="name==='preferences'">此时验证集全对率 <b>{{percent(active.stages.dpo.curve[idx].exact)}}</b>，双降且间隔变大 <b>{{active.stages.dpo.curve[idx].both_down}} / 250</b>。</span>
    <span v-else-if="name==='sampling'">每条线对应一个组大小，每轮共生成 128 条。训练量按最近 10 轮取均值，验证量按单个检查点记录。</span>
    <span v-else-if="name==='diagnose'">同一套 250 道验证题。四种配置均未在测试集复评。</span>
    <span v-else>每 20 步在 250 道验证题上贪心生成。两条线从同一个预训练权重出发。</span>
  </div>
</figure>
</template>

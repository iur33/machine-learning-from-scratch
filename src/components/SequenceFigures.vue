<script setup>
import {ref, computed} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const lookup=ref(true),word=ref(2)
const table=[[0,0],[1,-1],[2,3],[4,0]],ids=[2,1,2],up=[[1,2],[3,0],[-1,4]]
function col(i,k){return ids.reduce((s,id,j)=>s+(i===id?up[j][k]:0),0)}
const chars='^28+37=065$'.split('')
const n=ref(4),s=ref(3),current=ref(0)
const starts=computed(()=>Array.from({length:Math.floor((10-n.value)/s.value)+1},(_,k)=>k*s.value))
const base=computed(()=>starts.value[current.value]||0)
const val=ref(2),finalScore=ref(3),step=ref(.1),terminal=ref(false)
const mc=computed(()=>-.5+(terminal.value?0:.9*finalScore.value))
const td=computed(()=>-.5+(terminal.value?0:.9*val.value))
</script>
<template>
<figure v-if="name==='embedding'" class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>三次查表，两个编号</div><div class="switcher"><button :aria-pressed="lookup" @click="lookup=true">查表</button><button :aria-pressed="!lookup" @click="lookup=false">累加梯度</button></div></figcaption>
 <div class="embed-route dotted">
  <div><small>{{lookup?'嵌入表 E':'梯度表 ∇E'}}</small><button v-for="(v,i) in table" :key="i" :aria-pressed="word===i" @click="word=i"><span>id {{i}}</span><b>[{{(lookup?v:[col(i,0),col(i,1)]).join(', ')}}]</b></button></div>
  <Icon :name="lookup?'arrow':'back'" :size="25"/>
  <div><small>{{lookup?'读取结果 X':'上游梯度 G'}}</small><button v-for="(id,t) in ids" :key="t" :aria-pressed="word===id" @click="word=id"><span>{{['猫','看','猫'][t]}}</span><b>[{{(lookup?table[id]:up[t]).join(', ')}}]</b></button></div>
 </div>
 <div class="figure-readout"><span>选择一个编号或词，沿箭头查看对应行。这里只观察输入查表路径。</span><strong>编号 {{word}} 使用 {{ids.filter(i=>i===word).length}} 次</strong></div>
</figure>
<figure v-else-if="name==='windows'" class="lesson-figure tfig">
 <figcaption><div><Icon name="matrix"/>一段文本能切出几对输入与目标</div><button class="mini" @click="n=4;s=3;current=0">复位</button></figcaption>
 <div class="window-chart dotted">
  <div v-for="(title,i) in ['位置','原文','输入','目标']" :key="i"><small>{{title}}</small>
   <b v-for="(c,k) in chars" :key="k" :class="{base:i===1,hit:i>1&&k>=base+i-2&&k<base+n+i-2,off:i===3}">{{i===0?k:c}}</b>
  </div>
 </div>
 <div class="lab-sliders">
  <label>窗口长度 <b>{{n}}</b><input type="range" min="1" max="10" v-model.number="n" @input="current=0"></label>
  <label>步长 <b>{{s}}</b><input type="range" min="1" max="6" v-model.number="s" @input="current=0"></label>
 </div>
 <div class="tf-foot"><span>完整窗口 <b>{{starts.length}}</b> 个</span><label>选择起点<select v-model.number="current"><option v-for="(k,i) of starts" :key="k" :value="i">{{k}}</option></select></label></div>
 <div class="figure-readout"><span>原文中的同一列代表同一位置。将两条色带左端对齐，就得到预测关系。</span><strong>{{chars.slice(base,base+n).join('')}} → {{chars.slice(base+1,base+1+n).join('')}}</strong></div>
</figure>
<figure v-else-if="name==='targets'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>这一步的目标从哪里来</div><label class="tg-end"><input type="checkbox" v-model="terminal">检查后立即终止</label></figcaption>
 <div class="tf-foot"><span>当前估计 1</span><span>即时奖励 −0.5</span><span>折扣 0.9</span></div>
 <div class="target-compare dotted">
  <div v-for="([name,t],i) in [['MC',mc],['TD',td]]" :key="i">
   <b>{{name}}</b><small>{{i?'后继估计':'实际后续'}}　{{terminal?'无':i?val:finalScore}}</small>
   <span>目标 {{t.toFixed(3)}}</span><strong>更新到 {{(1+step*(t-1)).toFixed(3)}}</strong>
  </div>
 </div>
 <div class="lab-sliders"><label>后继估计 <b>{{val}}</b><input :disabled="terminal" type="range" min="-1" max="4" step=".1" v-model.number="val"></label>
 <label>学习率 <b>{{step}}</b><input type="range" min="0" max="1" step=".05" v-model.number="step"></label></div>
 <div class="tf-foot"><span>后续实际得分</span><div class="switcher"><button v-for="i in [3,-1]" :key="i" :aria-pressed="i===finalScore" :disabled="terminal" @click="finalScore=i">{{i}}</button></div></div>
 <div class="figure-readout"><span>{{terminal?'真正终止后没有未来，两个目标都是已经收到的奖励。':'只改动后继价值，MC 不变。只改实际的后续得分，本步 TD 目标不变。'}}</span></div>
</figure>
</template>

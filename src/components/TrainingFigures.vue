<script setup>
import {computed,ref} from 'vue'
import log from '../../projects/toy-mlp/report.json'
import Icon from './Icon.vue'
const props=defineProps({name:String})
const mode=computed(()=>props.name==='learncurve')
const pos=ref(mode.value?log.best-1:2)
const warm=ref(2)
const upper=computed(()=>mode.value?log.history.length-1:8)
const floor=computed(()=>mode.value?.35:0)
const curve=computed(()=>mode.value?log.history:Array.from({length:9},(_,j)=>{
  const p=(j-warm.value)/(8-warm.value)
  return [j<warm.value?j/warm.value:.2+.4*(1+Math.cos(Math.PI*p))]
}))
const xp=n=>46+n*440/upper.value
const yp=n=>194-(n-floor.value)/(mode.value?.45:1)*168
const path=k=>curve.value.map((pair,i)=>xp(i)+','+yp(pair[k])).join(' ')
const colors=['var(--blue)','var(--green)']
const marks=computed(()=>mode.value?[0,9,17,29,42]:[0,1,2,3,4,5,6,7,8])
</script>
<template>
 <figure class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>{{mode?'实测 · 小型分类器的交叉熵':'预热和余弦衰减'}}</div>
 <button v-if="mode" class="mini" @click="pos=pos===log.best-1?upper:log.best-1">{{pos===log.best-1?'看停止轮':'看最佳轮'}}</button>
 <button v-else class="mini" @click="warm=2;pos=2">复位</button></figcaption>
 <div class="line-board">
  <svg viewBox="0 0 520 232" role="img" :aria-label="mode?'43 轮完整训练记录，蓝色为训练，绿色为验证':'更新序号和学习率，棕色为预热区间'">
    <rect v-if="!mode" x="46" y="25" :width="xp(warm)-46" height="169" fill="var(--pale-orange)" opacity=".8"/>
    <g v-for="v in (mode?[.4,.5,.6,.7,.8]:[0,.2,.4,.6,.8,1])" :key="v">
      <text x="35" :y="yp(v)+4" text-anchor="end">{{v.toFixed(1)}}</text><line x1="46" x2="486" :y1="yp(v)" :y2="yp(v)" stroke="var(--line)" stroke-width="1.5"/>
    </g>
    <text v-for="v in marks" :key="v" :x="xp(v)" y="218" text-anchor="middle">{{v+(mode?1:0)}}</text>
    <line v-if="mode" :x1="xp(log.best-1)" :x2="xp(log.best-1)" y1="20" y2="194" stroke="var(--green)" stroke-dasharray="4 4" stroke-width="1.7"/>
    <line :x1="xp(pos)" :x2="xp(pos)" y1="20" y2="194" stroke="var(--amber)" stroke-width="1.8"/>
    <g v-for="(_,i) in curve[0]" :key="i">
     <polyline :points="path(i)" fill="none" :stroke="colors[i]" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
     <circle :cx="xp(pos)" :cy="yp(curve[pos][i])" :fill="colors[i]" r="5.6" stroke="var(--panel)" stroke-width="1.4"/>
    </g>
  </svg>
 </div>
 <div class="lab-sliders"><label>{{mode?'训练轮次':'调度位置'}} <b>{{pos+(mode?1:0)}}</b><input type="range" min="0" :max="upper" v-model.number="pos"></label>
 <label v-if="!mode">预热步数 <b>{{warm}}</b><input type="range" min="0" max="7" v-model.number="warm"></label></div>
 <div class="tf-foot" v-if="mode"><b style="color:var(--blue)">训练 {{curve[pos][0].toFixed(4)}}</b><b>验证 {{curve[pos][1].toFixed(4)}}</b><span>最低验证损失在第 {{log.best}} 轮</span></div>
 <div class="figure-readout">
   <template v-if="mode"><span>每轮先训练，再评估。连续 25 轮没有刷新最低验证损失时，恢复最佳快照。</span><strong>{{pos+1===log.best?'保存的最佳轮':pos===upper?'停止训练':'第 '+(pos+1)+' 轮'}}</strong></template>
   <template v-else><span>横轴是调度位置，纵轴是学习率相对峰值的比例。预热结束后降到峰值的 20%。</span><strong>{{(curve[pos][0]*100).toFixed(2)}}%</strong></template>
 </div>
 </figure>
</template>

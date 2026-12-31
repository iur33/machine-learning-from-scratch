<script setup>
import {computed} from 'vue'
import {format,caption,seriesFor,metrics} from '../experiment'
const props=defineProps({run:Object,view:String,metric:String,idx:Number,mini:Boolean})
const emit=defineEmits(['move'])
const series=computed(()=>seriesFor(props.view,props.run,props.metric))
const key=computed(()=>series.value[0].key)
const bounds=computed(()=>{
 const v=series.value.flatMap(s=>s.data.map(r=>r.y)).filter(Number.isFinite)
 if(metrics[key.value][1])return [0,1]
 if(key.value==='both_down')return [0,250]
 const m=Math.min(...v), M=Math.max(...v)
 if(M===m)return [Math.min(m-1,0),Math.max(M+1,1)]
 const margin=(M-m)*.08
 const zero=['loss','rollout_kl','entropy','gap'].includes(key.value)
 return [zero?Math.min(0,m-margin):Math.max(m-margin,m>=0?0:-Infinity),M+margin]
})
const width=computed(()=>props.mini?384:560)
const height=computed(()=>props.mini?193:241)
const left=69,top=19
const actual=computed(()=>width.value-left-22)
const x=i=>left+actual.value*i/10
const y=v=>top+(bounds.value[1]-v)/(bounds.value[1]-bounds.value[0])*(height.value-56)
const ticks=computed(()=>[0,.5,1].map(f=>bounds.value[0]+(bounds.value[1]-bounds.value[0])*f))
function tick(v){
 if(metrics[key.value][1])return Math.round(v*100)+'%'
 return Math.abs(v)<1e-8?'0':Math.abs(v)<.001?v.toExponential(0):String(Number(v.toPrecision(3)))
}
function line(s){return s.data.map((p,i)=>p.y!=null?[x(i),y(p.y)].join(','):null).filter(Boolean).join(' ')}
function move(event){
 const rect=event.currentTarget.getBoundingClientRect()
 const u=(event.clientX-rect.left)*width.value/rect.width
 const i=Math.min(10,Math.max(0,Math.round((u-left)*10/actual.value)))
 emit('move',i)
}
</script>
<template>
  <div class="exp-panel" :class="{miniChart:mini}">
    <div class="exp-title"><b>{{caption(metric)}}</b><small>第 {{series[0].data[idx].x}} 步</small></div>
    <svg :viewBox="'0 0 '+width+' '+height" role="img" :aria-label="caption(metric)+'随训练步数的变化，数值可通过下方滑块查阅'" @pointermove="e=>e.pointerType==='mouse'&&move(e)" @click="move">
      <g v-for="(v,i) in ticks" :key="i">
        <line :x1="left" :x2="x(10)" :y1="y(v)" :y2="y(v)" stroke="var(--line2)" :stroke-dasharray="i===0?'':'4 4'"/>
        <text :x="left-9" :y="y(v)+5" text-anchor="end">{{tick(v)}}</text>
      </g>
      <text v-for="t in [0,2,4,6,8,10]" :key="t" :x="x(t)" :y="height-12" text-anchor="middle">{{series[0].data[t].x}}</text>
      <line :x1="x(idx)" :x2="x(idx)" :y1="top" :y2="height-37" stroke="var(--sub)" stroke-dasharray="4 3"/>
      <g v-for="(s,j) of series" :key="j">
        <polyline fill="none" :stroke="s.color" :stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" :points="line(s)" :stroke-dasharray="j===1?'7 4':j===2?'3 4':j===3?'9 3 2 3':''"/>
        <template v-for="(point,i) in s.data" :key="i">
          <circle v-if="point.y!=null" :cx="x(i)" :cy="y(point.y)" :r="i===idx?5.7:2.6" :fill="s.color" :stroke="i===idx?'var(--panel)':'none'" stroke-width="1.7"/>
        </template>
      </g>
    </svg>
    <div class="exp-legend"><span v-for="(s,j) of series" :key="j" :style="{color:s.color}"><i></i>{{s.label}} <b>{{format(s.key,s.data[idx].y)}}</b></span></div>
  </div>
</template>

<script setup>
import {ref,computed} from 'vue'
import valley from '../../projects/illustrations/valley.json'
import Icon from './Icon.vue'
defineProps({name:String})
const colors=['var(--blue)','var(--green)','var(--amber)']
const fmt=(x,n=3)=>Number(x.toFixed(n)).toString()
const dim=ref(0),cursor=ref(-1)
function cdf(x){
  const t=1/(1+.2316419*Math.abs(x))
  const tail=Math.exp(-x*x/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+1.330274429*t))))
  return x==0?.5:x<0?tail:1-tail
}
const acts=[
  ['ReLU',x=>Math.max(0,x),x=>Number(x>0)],
  ['GELU',x=>x*cdf(x),x=>cdf(x)+x*Math.exp(-x*x/2)/Math.sqrt(2*Math.PI)],
  ['SiLU',x=>x/(1+Math.exp(-x)),x=>{const s=1/(1+Math.exp(-x));return s+x*s*(1-s)}]
]
const val=(a,x)=>a[1+dim.value](x)
const cx=x=>260+59*x
const cy=y=>dim.value===0?206-43*y:178-118*y
const graph=a=>Array.from({length:401},(_,k)=>[cx((k-200)/50),cy(val(a,(k-200)/50))].join(',')).join(' ')
const input=ref(2),back=ref(false)
const u=computed(()=>[input.value,3-input.value])
const h=computed(()=>u.value.map(z=>Math.max(0,z)))
const prediction=computed(()=>2*h.value[0]+3*h.value[1])
const error=computed(()=>prediction.value-6)
const du=computed(()=>u.value.map((v,i)=>v>0?[2,3][i]*error.value:0))
const dx=computed(()=>du.value[0]-du.value[1])
const bpNodes=computed(()=>[
  [45,112,'x',input.value,dx.value],
  [168,53,'u₁',u.value[0],du.value[0]],[168,171,'u₂',u.value[1],du.value[1]],
  [292,53,'h₁',h.value[0],2*error.value],[292,171,'h₂',h.value[1],3*error.value],
  [415,112,'ŷ',prediction.value,error.value],[537,112,'L',error.value**2/2,1]
])
const bpEdges=[[84,101,129,61],[84,123,129,163],[207,53,253,53],[207,171,253,171],[331,61,376,101],[331,163,376,123],[454,112,498,112]]
const step=ref(7),pathIds=Object.keys(valley),vcol=['var(--blue)','var(--amber)','var(--green)']
const pos=([x,y])=>[263+66*x,128-66*y]
const line=method=>valley[method].slice(0,step.value+1).map(t=>pos(t).join(',')).join(' ')
const point=m=>valley[m][step.value]
const mode=ref(0),pick=ref([0,0,1])
const tensors=[[[1,3,5],[4,0,2]],[[3,7,8],[0,2,-1]]]
const match=(b,t,d)=>mode.value===0?d===pick.value[2]:b===pick.value[0]&&t===pick.value[1]
const selected=computed(()=>{const [b,t,d]=pick.value;return tensors[b][t][d]})
const group=computed(()=>mode.value===0?tensors.flat().map(v=>v[pick.value[2]]):tensors[pick.value[0]][pick.value[1]])
const mean=computed(()=>mode.value===2?0:group.value.reduce((a,b)=>a+b,0)/group.value.length)
const second=computed(()=>group.value.reduce((a,b)=>a+(b-mean.value)**2,0)/group.value.length)
const picture=[[1,2,0,3],[0,3,1,4],[2,1,4,1],[3,2,0,2]]
const stride=ref(1),pad=ref(0),location=ref([0,0])
const pixels=computed(()=>Array.from({length:4+2*pad.value},(_,i)=>Array.from({length:4+2*pad.value},(_,j)=>picture[i-pad.value]?.[j-pad.value]??0)))
const patch=(i,j)=>[0,1].map(a=>pixels.value[i*stride.value+a].slice(j*stride.value,j*stride.value+2))
const size=computed(()=>Math.floor((pixels.value.length-2)/stride.value)+1)
const values=computed(()=>Array.from({length:size.value},(_,i)=>Array.from({length:size.value},(_,j)=>{const a=patch(i,j);return a[0][0]-a[1][1]})))
const focus=computed(()=>patch(...location.value))
function hit(i,j){return [i,j].every((n,k)=>n>=stride.value*location.value[k]&&n<stride.value*location.value[k]+2)}
const showState=ref(false),rw=ref(.5),initial=ref(.2),forget=ref(.9),depth=ref(6)
const rseq=computed(()=>{
 let h=initial.value,product=1
 const data=[[h,1]]
 for(let k=1;k<=6;k++){
   h=Math.tanh(rw.value*h)
   product*=rw.value*(1-h*h)
   data.push([h,product])
 }
 return data
})
</script>
<template>
<figure v-if="name==='activations'" class="lesson-figure tfig">
 <figcaption><div><Icon name="sliders"/>同一个输入，三种激活</div>
 <div class="switcher"><button v-for="(a,i) in ['函数值','局部导数']" :key="a" :aria-pressed="dim===i" @click="dim=i">{{a}}</button></div></figcaption>
 <div class="line-board">
  <svg viewBox="0 0 520 246" role="img" aria-label="ReLU、GELU、SiLU 在负四到正四区间的曲线">
   <g stroke="var(--line2)" fill="none">
    <path d="M260 11V224"/><path :d="'M14 '+cy(0)+'H506'"/>
    <path v-for="v in (dim?[.5,1]:[1,2,3,4])" :key="v" :d="'M20 '+cy(v)+'H500'" stroke-dasharray="2 5"/>
   </g>
   <text v-for="v in [-4,-2,0,2,4]" :key="v" :x="cx(v)" y="240" text-anchor="middle">{{v}}</text>
   <text v-for="v in (dim?[.5,1]:[1,2,3,4])" :key="v" x="7" :y="cy(v)+4">{{v}}</text>
   <polyline v-for="(a,i) in acts" :key="i" :points="graph(a)" fill="none" :stroke="colors[i]" stroke-width="2.7" :stroke-dasharray="i===1?'6 2':''"/>
   <path :d="'M'+cx(cursor)+' 14V224'" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 3"/>
   <circle v-for="(a,i) in acts" :key="i" :cx="cx(cursor)" :cy="cy(val(a,cursor))" r="5" :fill="colors[i]" stroke="var(--bg)"/>
  </svg>
 </div>
 <div class="lab-sliders"><label>输入 x <b>{{cursor.toFixed(2)}}</b><input v-model.number="cursor" type="range" min="-4" max="4" step=".05"></label></div>
 <div class="tf-foot"><b v-for="(a,i) in acts" :key="i" :style="{color:colors[i]}">{{a[0]}}　{{val(a,cursor).toFixed(4)}}</b></div>
 <div class="figure-readout"><span>{{dim?'ReLU 在 0 处不可导，图上采用程序约定的 0。':'切到局部导数，比较同一输入处三条曲线的斜率。'}} GELU 曲线按正态分布函数数值近似绘制。</span></div>
</figure>
<figure v-else-if="name==='graph'" class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>一条输入，两个隐藏单元</div><div class="switcher">
  <button :aria-pressed="!back" @click="back=false">前向值 →</button><button :aria-pressed="back" @click="back=true">← 反向梯度</button>
 </div></figcaption>
 <div class="line-board dotted bp-flow">
 <svg viewBox="0 0 582 230" role="img" aria-label="输入分别进入两条仿射和 ReLU 分支，按 2 和 3 加权得到预测，目标为 6">
   <defs><marker id="bp-arrow" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto-start-reverse"><path d="M0 0L6 3L0 6Z" :fill="back?'var(--amber)':'var(--green)'"/></marker></defs>
   <line v-for="([a,b,c,d],i) in bpEdges" :key="i" :x1="back?c:a" :x2="back?a:c" :y1="back?d:b" :y2="back?b:d" :stroke="back?'var(--amber)':'var(--green)'" stroke-width="2.7" marker-end="url(#bp-arrow)"/>
   <g v-for="([x,y,n,f,g],i) in bpNodes" :key="n" :transform="'translate('+x+' '+y+')'">
    <rect x="-38" width="76" height="68" y="-34" rx="12" :fill="back?'var(--pale-orange)':'var(--tint)'" :stroke="back?'var(--amber)':'var(--accent-line)'"/>
    <text y="-6" :style="{fill:'var(--ink)'}">{{n}}</text><text class="bp-value" y="22" :style="{fill:back?'var(--amber)':'var(--green)'}">{{fmt(back?g:f,2)}}</text>
   </g>
   <text x="234" y="122">ReLU</text><text x="354" y="58">×2</text><text x="354" y="183">×3</text>
 </svg>
 </div>
 <div class="lab-sliders"><label>输入 x <b>{{input}}</b><input type="range" min="-1" max="4" step=".5" v-model.number="input"></label></div>
 <div class="tf-foot"><span>u₁ = x</span><span>u₂ = 3 − x</span><span>L = (ŷ − 6)² / 2</span></div>
 <div class="figure-readout"><span>{{back?'框内为损失对各节点的导数。第二支沿 −1 返回。':'两条分支先取正部，再分别乘 2 和 3。'}}</span>
 <strong v-if="back">dL/dx = {{du[0]}} − ({{du[1]}}) = {{fmt(dx)}}</strong><strong v-else>ŷ = {{prediction}} · L = {{fmt(error**2/2)}}</strong></div>
</figure>
<figure v-else-if="name==='canyon'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>同一片等高线上的三条路径</div><button class="mini" @click="step=0">回到起点</button></figcaption>
 <div class="line-board valley">
 <svg viewBox="0 0 526 267" role="img" aria-label="二次目标函数的等高线与三种优化器的位置，不含采样噪声">
  <path d="M7 128H515M263 7V253" stroke="var(--line2)"/>
  <ellipse v-for="r in [.5,1,1.75,2.5,3.25,4,5,5.7]" :key="r" cx="263" cy="128" :rx="66*r" :ry="66*r/Math.sqrt(10)" stroke="var(--line2)" stroke-dasharray="3 3" fill="none"/>
  <text x="509" y="121">x</text><text x="270" y="14">y</text><text x="438" y="17">起点</text>
  <text v-for="x in [-3,-2,-1,1,2,3]" :key="x" :x="pos([x,0])[0]" y="262" text-anchor="middle">{{x}}</text>
  <text v-for="y in [-1,0,1]" :key="y" x="4" :y="pos([0,y])[1]+4">{{y}}</text>
  <g v-for="(method,i) in pathIds" :key="method">
   <polyline :points="line(method)" fill="none" :stroke="vcol[i]" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
   <circle v-for="(p,j) of valley[method].slice(0,step)" :key="j" :cx="pos(p)[0]" :cy="pos(p)[1]" r="2.8" :fill="vcol[i]"/>
   <circle :cx="pos(point(method))[0]" :cy="pos(point(method))[1]" r="5.5" :fill="vcol[i]" stroke="var(--panel)" stroke-width="1.5"/>
  </g>
 </svg>
 </div>
 <div class="lab-sliders"><label>更新次数 <b>{{step}} / 20</b><input v-model.number="step" type="range" min="0" max="20"></label></div>
 <div class="tf-foot"><b v-for="(m,i) in pathIds" :key="m" :style="{color:vcol[i]}">{{m}}　({{point(m).map(v=>v.toFixed(2)).join(', ')}})</b></div>
 <div class="figure-readout"><span>从 (3, 1.5) 出发。虚线表示相同的 (x² + 10y²) / 2，颜色表示不同更新规则。仅示意轨迹。</span></div>
</figure>
<figure v-else-if="name==='norm'" class="lesson-figure tfig">
 <figcaption><div><Icon name="matrix"/>哪些数参加同一次统计</div><div class="switcher"><button v-for="(s,i) in ['BN','LN','RMSNorm']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div></figcaption>
 <div class="slice-chart dotted">
  <div v-for="(a,b) in tensors" :key="b">
   <div>样本 {{b+1}}</div><div v-for="(r,t) in a" :key="t">
    <small>t{{t+1}}</small><button v-for="(v,d) in r" :key="d" :aria-label="'样本'+(b+1)+' 位置'+(t+1)+' 特征'+(d+1)" :class="{focus:match(b,t,d),chosen:pick[0]===b&&pick[1]===t&&pick[2]===d}" @click="pick=[b,t,d]">{{v}}</button>
   </div><div><small></small><small v-for="i in 3" :key="i">d{{i}}</small></div>
  </div>
 </div>
 <div class="tf-foot"><span>选中 <b>{{selected}}</b>　统计组 [{{group.join(', ')}}]</span><span>{{mode===2?'不减均值':'均值 '+fmt(mean)}}　{{mode===2?'均方':'方差'}} <b>{{fmt(second)}}</b></span></div>
 <div class="figure-readout"><span>点击任意坐标。训练态、无填充，缩放为 1，偏置为 0，ε = 10⁻⁵。</span><strong>结果 {{((selected-mean)/Math.sqrt(second+1e-5)).toFixed(4)}}</strong></div>
</figure>

<figure v-else-if="name==='conv'" class="lesson-figure tfig">
 <figcaption><div><Icon name="matrix"/>点一个输出，看它读了哪块输入</div><div class="switcher">
 <button v-for="s in [1,2]" :key="s" :aria-pressed="stride===s" @click="stride=s;location=[0,0]">步幅 {{s}}</button>
 <button :aria-pressed="pad===1" @click="pad=1-pad;location=[0,0]">填一圈零</button>
 </div></figcaption>
 <div class="corr-board dotted">
  <div><strong>输入</strong><div v-for="(r,i) in pixels" :key="i"><i v-for="(n,j) in r" :key="j" :class="{pad:pad&&(i===0||j===0||i===5||j===5),active:hit(i,j)}">{{n}}</i></div></div>
  <div class="conv-kernel"><strong>核</strong><div><i>1</i><i>0</i></div><div><i>0</i><i>−1</i></div></div>
  <div><strong>输出</strong><div v-for="(r,i) in values" :key="i"><button v-for="(n,j) in r" :key="j" :aria-label="'第'+(i+1)+'行第'+(j+1)+'列输出'" :aria-pressed="location[0]===i&&location[1]===j" @click="location=[i,j]">{{n}}</button></div></div>
 </div>
 <div class="tf-foot"><span>输出尺寸 <b>{{size}} × {{size}}</b></span><span>窗口起点（从 0 开始） <b>({{location.map(x=>x*stride).join(', ')}})</b></span></div>
 <div class="figure-readout"><span>按互相关约定，窗口左上减右下。</span><strong>{{focus[0][0]}} − {{focus[1][1]}} = {{values[location[0]][location[1]]}}</strong></div>
</figure>
<figure v-else-if="name==='rnn'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>沿时间展开六步</div><div class="switcher">
  <button :aria-pressed="!showState" @click="showState=false">状态值</button><button :aria-pressed="showState" @click="showState=true">对初值的导数</button>
 </div></figcaption>
 <div class="rnn-board dotted">
  <div v-for="(pair,i) of rseq" :key="i" :class="{neg:pair[+showState]<0}">
    <div><i :style="{height:Math.min(100,100*Math.abs(pair[+showState])/Math.max(1,...rseq.map(p=>Math.abs(p[+showState]))))+'%'}"></i></div>
    <b>{{fmt(pair[+showState])}}</b><small>t = {{i}}</small>
  </div>
 </div>
 <div class="lab-sliders">
  <label>初始状态 <b>{{initial}}</b><input v-model.number="initial" type="range" min="-1" max="1" step=".05"></label>
  <label>循环权重 <b>{{rw}}</b><input v-model.number="rw" type="range" min="-1.5" max="1.5" step=".05"></label>
 </div>
 <div class="figure-readout"><span>后续输入为 0。每步把上一状态乘循环权重，再过 tanh。条高按绝对值绘制，满格至少为 1，橙色表示负数。</span>
 <strong>∂h₆ / ∂h₀ = {{rseq[6][1].toFixed(5)}}</strong></div>
</figure>
<figure v-else-if="name==='memorypath'" class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>LSTM 中直接经过记忆的梯度</div><button class="mini" @click="forget=.9;depth=6">复位</button></figcaption>
 <div class="line-board">
 <svg viewBox="0 0 500 178" role="img" aria-label="固定遗忘门值，记忆路径系数随步数变化">
  <path d="M34 14V144H474" stroke="var(--line2)" fill="none"/>
  <path d="M34 82H474" stroke="var(--line2)" stroke-dasharray="4 4"/>
  <text x="13" y="25">1</text><text x="13" y="146">0</text>
  <polyline :points="Array.from({length:101},(_,k)=>[34+k*4.4,144-124*forget**k].join(',')).join(' ')" stroke="var(--green)" stroke-width="3" stroke-linecap="round" fill="none"/>
  <line :x1="34+4.4*depth" :x2="34+4.4*depth" y1="16" y2="144" stroke="var(--amber)" stroke-width="1.8" stroke-dasharray="4 2"/>
  <circle :cx="34+4.4*depth" :cy="144-124*forget**depth" r="5" fill="var(--amber)"/>
  <text v-for="k in [0,20,40,60,80,100]" :key="k" :x="34+4.4*k" y="166" text-anchor="middle">{{k}}</text>
 </svg>
 </div>
 <div class="lab-sliders">
  <label>固定遗忘门 <b>{{forget.toFixed(2)}}</b><input v-model.number="forget" type="range" min="0" max="1" step=".01"></label>
  <label>时间跨度 <b>{{depth}}</b><input v-model.number="depth" type="range" min="1" max="100" step="1"></label>
 </div>
 <div class="figure-readout"><span>冻结门和候选值，只看记忆直连路径。完整导数还需计入其他支路。</span>
 <strong>系数 {{forget**depth<.0001?(forget**depth).toExponential(2):(forget**depth).toFixed(5)}}</strong></div>
</figure>
</template>

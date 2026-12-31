<script setup>
import {ref,computed} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const tokens=['小猫','钻进','纸箱','它']
const q=[[1,0],[0,1.5],[.6,1.1],[2,.2]]
const k=[[2,0],[0,1.4],[1,1],[.5,0]]
const query=ref(3),mode=ref(false),temp=ref(1),pad=ref(false),cell=ref([3,0])
const activeK=computed(()=>pad.value?3:4)
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
function distribution(scores){
  const visible=scores.filter(v=>v!==null)
  if(!visible.length)return scores
  const max=Math.max(...visible)
  const exp=scores.map(v=>v==null?0:Math.exp(v-max))
  const sum=exp.reduce((a,b)=>a+b,0)
  return exp.map((v,j)=>scores[j]===null?null:v/sum)
}
const logits=computed(()=>q.map((row,i)=>k.map((key,j)=>
  i>=activeK.value||j>=activeK.value||(mode.value&&j>i)?null:dot(row,key)/(Math.sqrt(2)*temp.value))))
const weights=computed(()=>logits.value.map(distribution))
const row=computed(()=>weights.value[query.value])
const winner=computed(()=>row.value.indexOf(Math.max(...row.value.map(x=>x||0))))
const percent=p=>p===null?'屏蔽':(100*p).toFixed(1)+'%'
function curve(i){
  const tx=12.5+i*25
  return 'M 50 1 C 50 44 '+tx+' 49 '+tx+' 98'
}
function reset(){query.value=3;mode.value=false;temp.value=1;pad.value=false;cell.value=[3,0]}
// All three diagrams use the same four positions, queries and keys.
const pos=ref([3,0])
const factors=computed(()=>q[pos.value[0]].map((v,i)=>[v,k[pos.value[1]][i]]))
const entry=(a,b)=>Number(dot(a,b).toFixed(2))
const col=computed(()=>cell.value[1])
const line=computed(()=>cell.value[0])
const score=computed(()=>logits.value[line.value][col.value])
const val=computed(()=>weights.value[line.value][col.value])
const show=n=>n<0?'('+n+')':String(n)
</script>

<template>
<figure v-if="name==='flow'" class="lesson-figure flow">
  <figcaption>
    <div><Icon name="sliders"/>注意力流向</div>
    <div class="switcher" aria-label="可见范围">
      <button :aria-pressed="!mode" @click="mode=false">双向</button>
      <button :aria-pressed="mode" @click="mode=true">因果</button>
    </div>
  </figcaption>
  <div class="river dotted">
    <div class="query-label"><span>查询</span>{{tokens[query]}}</div>
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" class="branches" aria-hidden="true">
      <g v-for="(p,j) of row" :key="j">
        <path :d="curve(j)" fill="none" vector-effect="non-scaling-stroke" :stroke-width="p===null?1:1.5+p*16" :stroke="p===null?'var(--faint)':'var(--stream)'" :stroke-opacity="p===null?1:.3+.7*p" :stroke-dasharray="p===null?'4 4':undefined"/>
      </g>
    </svg>
    <div class="token-grid">
      <button v-for="(token,j) of tokens" :key="token" :class="{maximum:j===winner,blocked:row[j]===null}" :aria-pressed="query===j" :aria-label="'选取查询 '+token" @click="query=j">
        <span>{{percent(row[j])}}</span><strong>{{token}}</strong>
      </button>
    </div>
  </div>
  <div class="figure-foot"><Icon name="cursor" :size="15"/><span>点击词块切换查询</span><strong aria-live="polite"><template v-if="mode&&query===3">末词没有未来词，试选“钻进”</template><template v-else>“{{tokens[query]}}”对“{{tokens[winner]}}”的权重最大</template></strong></div>
</figure>

<figure v-else-if="name==='matrix'" class="lesson-figure">
  <figcaption><div><Icon name="matrix"/>从查询和键算出一个分数</div><button class="mini" @click="pos=[3,0]"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="matrix-key"><span v-for="(token,i) of tokens" :key="token">{{i+1}} · {{token}}</span></div>
  <div class="matrices">
    <div>
      <b>Q <small>4 × 2</small></b>
      <div class="mat" style="--cols:2">
        <template v-for="(r,i) in q" :key="i">
          <button v-for="(v,j) of r" :key="j" :class="{hl:i===pos[0]}" :aria-pressed="i===pos[0]"
            :aria-label="tokens[i]+'的查询，第 '+(j+1)+' 项 '+v" @click="pos[0]=i">{{v}}</button>
        </template>
      </div>
    </div>
    <span>×</span>
    <div>
      <b>Kᵀ <small>2 × 4</small></b>
      <div class="mat" style="--cols:4">
        <template v-for="a of [0,1]" :key="a">
          <button v-for="(r,j) of k" :key="j" :class="{hl2:j===pos[1]}" :aria-pressed="j===pos[1]"
            :aria-label="tokens[j]+'的键，第 '+(a+1)+' 项 '+r[a]" @click="pos[1]=j">{{r[a]}}</button>
        </template>
      </div>
    </div>
    <span>=</span>
    <div class="last-matrix">
      <b>QKᵀ <small>4 × 4</small></b>
      <div class="mat" style="--cols:4">
        <template v-for="(r,i) of q" :key="i">
          <button v-for="(key,j) of k" :key="j" :class="{lit:pos[0]===i&&pos[1]===j}"
            :aria-pressed="pos[0]===i&&pos[1]===j" :aria-label="tokens[i]+' 查询 '+tokens[j]+'，点积 '+entry(r,key)" @click="pos=[i,j]">{{entry(r,key)}}</button>
        </template>
      </div>
    </div>
  </div>
  <div class="figure-readout" aria-live="polite">
    <b>第 {{pos[0]+1}} 行“{{tokens[pos[0]]}}” × 第 {{pos[1]+1}} 列“{{tokens[pos[1]]}}”</b>
    <code>{{factors.map(([a,b])=>show(a)+' × '+show(b)).join(' + ')}} = {{entry(q[pos[0]],k[pos[1]])}}</code>
  </div>
  <div class="figure-foot">点结果格追踪一行和一列。这里是原始点积，整行除以 √2 再做 Softmax，才能读出权重。</div>
</figure>

<figure v-else class="lesson-figure">
  <figcaption><div><Icon name="sliders"/>注意力权重热力图</div><button class="mini" @click="reset"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="heat">
    <div class="grid-heat">
      <small>Q ＼ K</small>
      <strong v-for="(t,j) of tokens" :key="t">{{j>=activeK?'填充':t}}</strong>
      <template v-for="(r,i) of weights" :key="i">
        <strong>{{i>=activeK?'填充':tokens[i]}}</strong>
        <button v-for="(p,j) of r" :key="j" :aria-pressed="line===i&&col===j" :aria-label="(i>=activeK?'填充':tokens[i])+' 对 '+(j>=activeK?'填充':tokens[j])+' '+percent(p)" :class="{void:p===null}"
         :style="p===null?{}:{backgroundColor:'rgba(9, 149, 119,'+(.06+.94*p)+')',color:p>.57?'#fff':'var(--ink)'}"
         @mouseenter="cell=[i,j]" @focus="cell=[i,j]" @click="cell=[i,j]">
          {{p===null?'—':p.toFixed(3)}}
        </button>
      </template>
    </div>
    <div class="heat-options">
      <label><input type="checkbox" v-model="mode"/>因果掩码</label>
      <label><input type="checkbox" v-model="pad"/>末位改成填充</label>
      <label class="ranger"><span>温度 τ <b>{{temp.toFixed(1)}}</b></span><input type="range" min=".2" max="2" step=".1" v-model.number="temp" aria-label="温度"/></label>
      <small>温度越低，权重越集中在分数高的键上。默认 τ = 1。</small>
    </div>
  </div>
  <div class="figure-readout heat-readout">
    <b>行 {{line+1}}“{{line>=activeK?'填充':tokens[line]}}” · 列 {{col+1}}“{{col>=activeK?'填充':tokens[col]}}”</b>
    <span v-if="val===null">{{line>=activeK?'本行是填充位置，跳过计算。':col>=activeK?'键是填充位置，权重为零。':'这是未来词元，因果掩码将其权重置零。'}}</span>
    <template v-else>
      <code>[{{q[line].join(', ')}}] · [{{k[col].join(', ')}}] / (√2 × {{temp.toFixed(1)}}) = {{score.toFixed(3)}}</code>
      <strong>归一化后 {{percent(val)}}</strong>
    </template>
  </div>
  <div class="figure-foot">选择任意单元格看分数。每行独立归一化，表中数值经过四舍五入。</div>
</figure>
</template>

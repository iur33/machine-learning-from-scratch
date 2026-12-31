<script setup>
import {ref,computed} from 'vue'
import Icon from './Icon.vue'
defineProps({name:String})
const r=ref(8),ranks=[1,2,4,8,16,32,64]
const ratio=computed(()=>100*r.value*2/4096)
const dimension=ref('4096,4096'),count=ref(1),rank=ref(8),alpha=ref(16)
const shape=computed(()=>dimension.value.split(',').map(Number))
const frozen=computed(()=>shape.value[0]*shape.value[1]*count.value)
const delta=computed(()=>rank.value*(shape.value[0]+shape.value[1])*count.value)
const proportion=computed(()=>delta.value/frozen.value*100)
const fmt=v=>v.toLocaleString('en-US')
const step=ref(0)
const steps=[
  ['零增量初始化','[0, 0]ᵀ','[1, 3]','待计算','待计算','A 已经可以提取出 U = 3，但 B 把分支输出变成了零。'],
  ['第一次反传','[0, 0]ᵀ','[1, 3]','[0, 0, 0]','[6, 12]ᵀ','回到 A 的梯度需要经过 B。B 此刻为零，所以 A 的三个偏导都是零。'],
  ['更新与重新前向','[−0.5, −1]ᵀ','[−2, −3]','已清空','已清空','用 1/12 的学习率更新后清空旧梯度。此时基础层没变，分支输出变成 [−3, −6]。'],
  ['第二次反传','[−0.5, −1]ᵀ','[−2, −3]','[−10, −5, −5]','[6, 12]ᵀ','传给 U 的梯度现在是 −5，所以 A 得到了非零梯度。这里用线性标量验算，G 与 U 都没变，因此 B 的梯度也和第一次相同。']
]
const active=computed(()=>steps[step.value])
const q=ref(false),v=ref(false)
const weight=computed(()=>q.value ? .9 : .75)
const x=computed(()=>2*(1-weight.value)+(v.value?2:0)*weight.value)
</script>
<template>
<figure v-if="name==='branch'" class="lesson-figure branch">
  <figcaption><div><Icon name="sliders"/>冻结主干与低秩分支</div><div class="key"><span>冻结</span><span>可训练</span></div></figcaption>
  <div class="dotted lora-schema">
    <svg class="wide-schema" viewBox="0 30 640 178" role="img" aria-label="同一输入送到冻结权重与可训练分支。两次小投影的缩放结果加到原层输出上。">
      <defs>
        <marker id="arrowG" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 8 4 0 8Z" fill="var(--green)"/></marker>
        <marker id="arrowB" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 8 4 0 8Z" fill="var(--muted)"/></marker>
      </defs>
      <g fill="none" stroke="var(--muted)" stroke-width="2" marker-end="url(#arrowB)">
        <path d="M78 98H157"/><path d="M294 98H478"/><path d="M522 98H562"/>
      </g>
      <g fill="none" stroke="var(--green)" stroke-width="2.4" marker-end="url(#arrowG)">
        <path d="M115 98V164Q115 174 125 174H158"/><path d="M292 174H331"/>
        <path d="M461 174H490Q500 174 500 164V120"/>
      </g>
      <circle cx="115" cy="98" r="4" fill="var(--green)"/>
      <g class="schema-label" text-anchor="middle">
        <rect x="9" y="74" width="68" height="48" rx="10" fill="var(--panel)" stroke="var(--line2)"/>
        <text x="43" y="105" font-size="20">X</text>
        <rect x="564" y="74" width="68" height="48" rx="10" fill="var(--panel)" stroke="var(--line2)"/>
        <text x="598" y="105" font-size="20">Y</text>
        <rect x="162" y="68" width="130" height="60" rx="9" fill="var(--soft)" stroke="var(--line2)"/>
        <text x="227" y="93" font-size="17">原权重 W₀</text>
        <text x="227" y="114" class="technical">4096 × 4096</text>
        <text x="382" y="85" font-size="15" fill="var(--muted)">基础层输出</text>
        <circle cx="500" cy="98" r="20" fill="var(--panel)" stroke="var(--line2)" stroke-width="1.6"/>
        <path d="M491 98h18m-9-9v18" stroke="var(--ink)" stroke-width="2"/>
        <rect x="162" y="147" width="130" height="54" rx="9" fill="var(--tint)" stroke="var(--accent-line)"/>
        <rect x="331" y="147" width="130" height="54" rx="9" fill="var(--tint)" stroke="var(--accent-line)"/>
        <text x="227" y="169" font-size="16" class="green">A · 降维</text>
        <text x="227" y="189" class="technical green">{{r}} × 4096</text>
        <text x="396" y="169" font-size="16" class="green">B · 升维</text>
        <text x="396" y="189" class="technical green">4096 × {{r}}</text>
        <text x="540" y="160" font-size="16" class="green">× α/r</text>
        <text x="43" y="57" font-size="15" fill="var(--muted)">输入</text>
        <text x="598" y="57" font-size="15" fill="var(--muted)">输出</text>
      </g>
    </svg>
    <svg class="narrow-schema" viewBox="0 0 320 212" role="img" aria-label="冻结主干和低秩增量分别计算，然后相加">
      <defs>
        <marker id="smallG" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 8 4 0 8Z" fill="var(--green)"/></marker>
        <marker id="smallB" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 8 4 0 8Z" fill="var(--muted)"/></marker>
      </defs>
      <g stroke="var(--muted)" stroke-width="2" fill="none" marker-end="url(#smallB)">
        <path d="M160 32V47H76V77"/><path d="M76 133V169H143"/>
        <path d="M160 183V193"/>
      </g>
      <g fill="none" stroke="var(--green)" stroke-width="2" marker-end="url(#smallG)">
        <path d="M160 47H243V59"/><path d="M243 97V109"/><path d="M243 147V169H177"/>
      </g>
      <g text-anchor="middle" fill="var(--ink)" font-size="14" font-weight="570">
        <rect x="110" y="2" width="100" height="30" rx="8" fill="var(--panel)" stroke="var(--line2)"/>
        <text x="160" y="22">输入 X</text>
        <rect x="10" y="78" width="132" height="54" rx="8" fill="var(--soft)" stroke="var(--line2)"/>
        <text x="76" y="100">冻结 W₀</text><text x="76" y="120" font-size="13">4096 × 4096</text>
        <rect x="176" y="59" width="134" height="38" rx="7" fill="var(--tint)" stroke="var(--accent-line)"/>
        <rect x="176" y="109" width="134" height="38" rx="7" fill="var(--tint)" stroke="var(--accent-line)"/>
        <text x="243" y="83" fill="var(--green)">A　{{r}} × 4096</text>
        <text x="243" y="133" fill="var(--green)">B　4096 × {{r}}</text>
        <text x="270" y="172" font-size="13" fill="var(--green)">× α/r</text>
        <circle cx="160" cy="169" r="14" fill="var(--panel)" stroke="var(--line2)"/>
        <text x="160" y="174" font-size="17">+</text><text x="160" y="207">输出 Y</text>
      </g>
    </svg>
  </div>
  <div class="rankbar"><label>秩 r<select aria-label="示意图的秩" v-model.number="r"><option v-for="n of ranks" :key="n">{{n}}</option></select></label>
    <span>可训练参数 <b>{{fmt(8192*r)}}</b><span class="portion"> · 原层的 {{ratio.toFixed(2)}}%</span></span>
  </div>
</figure>

<figure v-else-if="name==='budget'" class="lesson-figure">
  <figcaption><div><Icon name="sliders"/>可训练参数计算器</div><button class="mini" @click="dimension='4096,4096';rank=8;alpha=16;count=1"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="budget-input">
    <label>输入 → 输出<select v-model="dimension"><option value="4096,4096">4096 → 4096</option><option value="4096,1024">4096 → 1024</option><option value="768,768">768 → 768</option><option value="3,2">3 → 2 · 手算例</option></select></label>
    <label>同形投影数<select v-model.number="count"><option v-for="n of [1,2,4,32,64]" :key="n">{{n}}</option></select></label>
    <label>秩 r<select v-model.number="rank"><option v-for="n of ranks" :key="n">{{n}}</option></select></label>
    <label>缩放参数 α<select v-model.number="alpha"><option v-for="n of [...ranks,128]" :key="n">{{n}}</option></select></label>
  </div>
  <div class="comparison" aria-live="polite">
    <div><label>全参数更新 <b>{{fmt(frozen)}}</b></label><div><i :style="{width:Math.min(100,10000/proportion)+'%'}"></i></div></div>
    <div><label>低秩分支 <b>{{fmt(delta)}}</b></label><div><i :style="{width:Math.min(proportion,100)+'%'}"></i></div></div>
  </div>
  <div class="figure-readout"><span>缩放系数 <b>{{alpha / rank}}</b></span><span>参数占比 <b>{{proportion.toFixed(3)}}%</b></span><span>{{proportion>=100?'此时没有减少参数量。':'可训练参数量约为全参的 1 / '+(100/proportion).toFixed(2)}}</span></div>
  <div class="figure-foot">分母只包含被选中的投影。选择 3 → 2，再把秩改成 2，看看分支是否还划算。</div>
</figure>

<figure v-else-if="name==='steps'" class="lesson-figure">
  <figcaption><div><Icon name="sliders"/>跟踪两次反传</div><button class="mini" @click="step=0"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="step-tabs"><button v-for="(s,i) of steps" :key="i" :aria-pressed="i===step" @click="step=i">{{i+1}}　{{s[0]}}</button></div>
  <div class="gradient-grid">
    <div v-for="(label,i) of ['权重 B','输出 Y','A 的任务梯度','B 的任务梯度']" :key="i" :class="{tinted:step===3&&i===2||step===1&&i===3}"><small>{{label}}</small><b>{{active[i+1]}}</b></div>
  </div>
  <div class="figure-readout" aria-live="polite"><span>{{active[5]}}</span><button class="mini" @click="step=(step+1)%4">{{step===3?'从头看':'下一步'}} <Icon name="arrow" :size="14"/></button></div>
</figure>

<figure v-else class="lesson-figure">
  <figcaption><div><Icon name="sliders"/>把 LoRA 接到两词算例</div><button class="mini" @click="q=false;v=false"><Icon name="reset" :size="14"/>复位</button></figcaption>
  <div class="transfer-controls">
    <label><input type="checkbox" v-model="q"/>查询第 2 行从 1 改为 2</label>
    <label><input type="checkbox" v-model="v"/>值第 2 行从 [0, 4] 改为 [2, 4]</label>
  </div>
  <div class="transfer-result">
    <div><span>第 2 行权重</span><div class="prob-bar"><i :style="{width:100*(1-weight)+'%'}"></i></div><b>[{{(1-weight).toFixed(2)}}, {{weight.toFixed(2)}}]</b></div>
    <Icon name="arrow" :size="22"/>
    <div><span>第 2 行输出</span><b>[{{x.toFixed(2)}}, {{(4*weight).toFixed(2)}}]</b></div>
  </div>
  <div class="figure-foot">沿用 4.1 两词算例的输入与键。两个开关分别改变查询、值投影的第二行，各自只需秩 1 的增量。</div>
</figure>
</template>

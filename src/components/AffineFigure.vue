<script setup>
import {computed,ref} from 'vue'
import Icon from './Icon.vue'

const props=defineProps({name:String})
const gradient=props.name==='affine-grad'
const homes=['甲房','乙房'],features=['面积','房龄','距离'],tasks=['售价','月租']
const units=['万元','百元']
const original=[[1,2,-1],[3,0,1]],W=[[2,-1],[1,3],[-1,2]],b=[1,-2]
const Y=[[5,3],[3,-4]]
const transpose=A=>A[0].map((_,j)=>A.map(row=>row[j]))
const multiply=(A,B)=>A.map(row=>transpose(B).map(col=>row.reduce((s,x,j)=>s+x*col[j],0)))
// The distance experiment is local to the forward figure. Gradients use the original data.
const atReference=ref([false,false])
const X=computed(()=>original.map(([area,age,distance],i)=>[area,age,atReference.value[i]?0:distance]))
const subtotal=computed(()=>multiply(X.value,W))
const Z=computed(()=>subtotal.value.map(row=>row.map((v,k)=>v+b[k])))
const zero=ref(false)
const G=computed(()=>Z.value.map((row,i)=>row.map((z,k)=>zero.value&&i===0&&k===1?0:z-Y[i][k])))
const modes=gradient?['权重','输入','偏置']:['1 乘权重','2 加偏置']
const mode=ref(0),r=ref(0),c=ref(1)
const adding=computed(()=>!gradient&&mode.value===1)
function changeMode(next){
  if(next===mode.value)return
  mode.value=next
  // Both forward steps refer to the same house and prediction.
  if(gradient){
    r.value=next===2?1:0
    c.value=next===0?1:0
  }
}

function matrix(title,symbol,rows,cols,values){
  return {title,symbol,rows,cols,values}
}
const tables=computed(()=>{
  const sub=matrix('小计','XW',homes,tasks,subtotal.value)
  if(adding.value)return [
    sub,
    matrix('每行的偏置','',homes,tasks,homes.map(()=>b)),
    matrix('调整量','Z',homes,tasks,Z.value)
  ]
  if(!gradient)return [
    matrix('房屋特征','X',homes,features,X.value),
    matrix('权重','W',features,tasks,W),
    sub
  ]
  const g=matrix('预测梯度','G',homes,tasks,G.value)
  let a,d,title,symbol
  if(mode.value===0){
    a=matrix('按特征排','Xᵀ',features,homes,transpose(X.value))
    d=g
    title='权重梯度'
    symbol='∂L/∂W'
  }else if(mode.value===1){
    a=g
    d=matrix('按任务排','Wᵀ',tasks,features,transpose(W))
    title='输入梯度'
    symbol='∂L/∂X'
  }else{
    a=matrix('按任务排','Gᵀ',tasks,homes,transpose(G.value))
    d=matrix('系数','1',homes,['共用'],[[1],[1]])
    title='偏置梯度'
    symbol='∂L/∂b'
  }
  return [a,d,matrix(title,symbol,a.rows,d.cols,multiply(a.values,d.values))]
})
function choose(m,i,j){
  if(adding.value||m!==1)r.value=i
  if(adding.value||m!==0)c.value=j
}
function marked(m,i,j){
  if(adding.value||m===2)return r.value===i&&c.value===j
  return m===0?r.value===i:c.value===j
}
function cellLabel(m,t,i,j){
  const name=t.title+'，'+t.rows[i]+'，'+t.cols[j]+'，'+num(t.values[i][j])
  if(adding.value||m===2)return name+'，选中这一格'
  return name+(m===0?'，选中这一行':'，选中这一列')
}
const num=v=>String(v).replace('-','−')
const factor=v=>v<0?'('+num(v)+')':num(v)
const sign=v=>v<0?' − '+num(-v):' + '+num(v)
const products=computed(()=>{
  const [a,d]=tables.value
  const labels=gradient?a.cols:features
  return labels.map((label,h)=>{
    const left=gradient?a.values[r.value][h]:X.value[r.value][h]
    const right=gradient?d.values[h][c.value]:W[h][c.value]
    return {label,left,right,value:left*right}
  })
})
const sum=computed(()=>products.value.map(({value},i)=>i?sign(value):num(value)).join(''))
const target=computed(()=>{
  if(!gradient)return homes[r.value]+'的'+tasks[c.value]
  if(mode.value===0)return features[r.value]+'对'+tasks[c.value]+'的权重'
  if(mode.value===1)return homes[r.value]+'的'+features[c.value]+'特征'
  return tasks[r.value]+'偏置'
})
const guide=computed(()=>{
  if(adding.value)return '在同一格相加。每套房的售价加 1，月租减 2。'
  if(!gradient)return '取'+homes[r.value]+'这一行和'+tasks[c.value]+'这一列，按特征配对。'
  if(mode.value===0)return '两套房共用这个权重，按房子配对，再把两份贡献相加。'
  if(mode.value===1)return '同一项特征影响售价和月租，按任务配对，再把两份贡献相加。'
  return '每套房都加一次这个偏置，所以两套房的系数都是 1。'
})
const result=computed(()=>tables.value[2].values[r.value][c.value])
const basis=computed(()=>{
  const description=r.value===0?'大 10 平方米，房龄多 2 年':'大 30 平方米，房龄相同'
  const distance=atReference.value[r.value]?'距车站一样远':r.value===0?'离车站近 100 米':'离车站远 100 米'
  return '比起参照房，'+homes[r.value]+description+'，'+distance+'。'
})
const price=computed(()=>{
  const rent=c.value===1,base=rent?4000:200
  const amount=Z.value[r.value][c.value]*(rent?100:1)
  return num(base)+sign(amount)+' = '+num(base+amount)+(rent?' 元/月':' 万元')
})
</script>
<template>
<figure class="lesson-figure tfig affine" :data-figure="name">
  <figcaption>
    <div><Icon name="layers" :size="18"/>{{gradient?'求谁的梯度':'从特征算到价格'}}</div>
    <div class="switcher" role="group" :aria-label="gradient?'选择求导对象':'选择计算步骤'">
      <button v-for="(label,i) in modes" :key="label" :aria-pressed="mode===i" @click="changeMode(i)">{{label}}</button>
    </div>
  </figcaption>
  <div class="ax-stage dotted">
    <div class="ax-guide"><strong>{{target}}</strong><span>{{guide}}</span></div>
    <div class="ax-basis" v-if="!gradient">{{basis}}</div>
    <div class="ax-chart">
      <template v-for="(t,m) in tables" :key="m">
        <span v-if="m" class="ax-op" :class="{'ax-equals':m===2}" aria-hidden="true">{{m===2?'=':adding?'+':'×'}}</span>
        <div class="ax-term" :class="'ax'+m" role="group" :aria-label="t.title">
          <div class="ax-title">{{t.title}} <b v-if="t.symbol">{{t.symbol}}</b></div>
          <div class="ax-grid" :style="{'--cols':t.cols.length}">
            <span></span>
            <span v-for="(col,j) in t.cols" :key="col" :class="{active:j===c&&(m!==0||adding)}">{{col}}</span>
            <template v-for="(row,i) in t.values" :key="i">
              <span :class="{active:i===r&&(m!==1||adding)}">{{t.rows[i]}}</span>
              <button v-for="(v,j) in row" :key="j" :aria-label="cellLabel(m,t,i,j)" :aria-pressed="marked(m,i,j)" @click="choose(m,i,j)">{{num(v)}}</button>
            </template>
          </div>
          <small>{{t.rows.length}} 行 × {{t.cols.length}} 列</small>
        </div>
      </template>
    </div>
    <div class="ax-hint">第 {{r+1}} 行，第 {{c+1}} 列 · 点{{tables[2].title}}表可换一格</div>
  </div>
  <div class="ax-detail" role="status" aria-atomic="true">
    <div v-if="!adding" class="ax-terms">
      <div v-for="p in products" :key="p.label">
        <span>{{p.label}}</span>
        <b><span>{{factor(p.left)}}</span> × <span>{{factor(p.right)}}</span> = {{num(p.value)}}</b>
      </div>
    </div>
    <div v-if="gradient" class="ax-line ax-emphasis">
      <span>{{target}}的梯度</span>
      <b>{{sum}} = {{num(result)}}</b>
    </div>
    <template v-else>
      <div class="ax-line" :class="{'ax-emphasis':!adding}">
        <span>{{target}}小计（{{units[c]}}）</span><b>{{sum}} = {{num(subtotal[r][c])}}</b>
      </div>
      <div class="ax-line" :class="{'ax-emphasis':adding}">
        <span>小计 + {{tasks[c]}}偏置</span><b>{{num(subtotal[r][c])}} + {{factor(b[c])}} = {{num(Z[r][c])}} {{units[c]}}</b>
      </div>
      <div class="ax-line ax-price">
        <span>挂牌价 + 调整额</span><b>{{price}}</b>
      </div>
    </template>
  </div>
  <div v-if="gradient" class="tf-foot ax-change">
    <label><input type="checkbox" v-model="zero">把甲房月租误差改成 0</label>
    <span>甲房月租梯度 <b>G₁₂ = {{num(G[0][1])}}</b></span>
  </div>
  <div v-else class="tf-foot ax-change">
    <label><input type="checkbox" v-model="atReference[r]">把{{homes[r]}}到车站的距离改为 500 米</label>
    <span>距离特征 <b>{{num(X[r][2])}}</b>，{{tasks[c]}}偏置 <b>{{num(b[c])}}</b></span>
  </div>
</figure>
</template>

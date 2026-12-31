<script setup>
import {ref,computed} from 'vue'
import measurements from '../../projects/grouped-table/oof.json'
import Icon from './Icon.vue'
defineProps({name:String})
const x=[[1,2,-1],[3,0,1]],w=[[2,-1],[1,3],[-1,2]],g=[[1,-2],[3,1]]
const tr=a=>a[0].map((_,j)=>a.map(r=>r[j]))
const mul=(a,b)=>a.map(r=>tr(b).map(c=>r.reduce((s,v,h)=>s+v*c[h],0)))
const rows=[
 [['X','N × D',x],['W','D × K',w],['XW','N × K',mul(x,w)],'输入特征 D','输入中的一行样本，配上某个输出通道的一列权重。'],
 [['Xᵀ','D × N',tr(x)],['G','N × K',g],['∂L/∂W','D × K',mul(tr(x),g)],'样本 N','每列特征的贡献，要在所有样本上加起来。'],
 [['G','N × K',g],['Wᵀ','K × D',tr(w)],['∂L/∂X','N × D',mul(g,tr(w))],'输出通道 K','一个输入特征影响多个输出，反向时要汇总它们。']
]
const tab=ref(0),ri=ref(0),ci=ref(0)
const part=computed(()=>rows[tab.value])
function choose(m,i,j){if(m!==1)ri.value=i;if(m!==0)ci.value=j}
const calc=computed(()=>part.value[0][2][ri.value].map((v,k)=>[v,part.value[1][2][k][ci.value]].map(n=>n<0?'('+n+')':n).join(' × ')).join(' + '))
const trials=ref(3),hits=ref(2)
const like=(p,a)=>Math.pow(p,hits.value+a)*Math.pow(1-p,trials.value-hits.value+a)
const peak=a=>(hits.value+a)/(trials.value+2*a)
const coords=a=>Array.from({length:101},(_,i)=>[26+4.68*i,156-136*like(i/100,a)/like(peak(a),a)].join(',')).join(' ')
const z=ref([Math.log(2),0,0]),t=ref(1),target=ref(1),smooth=ref(0)
function softmax(z,T){
 const top=Math.max(...z),u=z.map(v=>Math.exp((v-top)/T))
 return u.map(v=>v/u.reduce((a,b)=>a+b))
}
const probs=computed(()=>softmax(z.value,t.value))
const label=computed(()=>probs.value.map((_,i)=>smooth.value/3+(i===target.value?1-smooth.value:0)))
const loss=computed(()=>-label.value.reduce((s,y,i)=>s+y*Math.log(probs.value[i]),0))
const p=ref(.9),q=ref(.99)
function swap(){const a=p.value;p.value=q.value;q.value=a}
const ent=(p,q)=>-p*Math.log(q)-(1-p)*Math.log(1-q)
const div=(p,q)=>ent(p,q)-ent(p,p)
const f=x=>x.toFixed(3)
const cutoff=ref(.5),source=ref('toy')
const data=computed(()=>source.value==='toy'?[[1,1,0,0],[.9,.4,.7,.3]]:[measurements.target,measurements.oof[source.value]])
function matrix(t){
 const c=[0,0,0,0]
 data.value[1].forEach((s,i)=>c[(data.value[0][i]?0:2)+(s>=t?0:1)]++)
 const [tp,fn,fp,tn]=c
 return {tp,fn,fp,tn,recall:tp/(tp+fn),precision:tp/(tp+fp||1),fpr:fp/(tn+fp),
 f1:2*tp/(2*tp+fp+fn||1),acc:(tp+tn)/data.value[1].length}
}
const cur=computed(()=>matrix(cutoff.value))
const roc=computed(()=>{
 const vals=Array.from(new Set(data.value[1])).sort((a,b)=>b-a)
 return ['35,177',...vals.map(v=>{const c=matrix(v);return [35+215*c.fpr,177-155*c.recall].join(',')})].join(' ')
})
const treeY=[0,0,1,0,1]
const cut=ref(2)
function impurity(y){const ratio=y.reduce((a,b)=>a+b)/y.length;return 2*ratio*(1-ratio)}
const branches=computed(()=>[treeY.slice(0,cut.value),treeY.slice(cut.value)])
const gain=computed(()=>impurity(treeY)-branches.value.reduce((s,b)=>s+b.length*impurity(b)/5,0))
</script>
<template>
<figure class="lesson-figure tfig" v-if="name==='affine'">
 <figcaption><div><Icon name="layers"/>点一个数，追踪它的来源</div>
 <div class="switcher"><button v-for="(s,k) in ['前向','求权重梯度','求输入梯度']" :key="k" :aria-pressed="tab===k" @click="tab=k;ri=ci=0">{{s}}</button></div>
 </figcaption>
 <div class="axes-chart dotted">
  <template v-for="([title,shape,nums],m) in part.slice(0,3)" :key="m">
   <span v-if="m" class="axes-op">{{m===1?'×':'='}}</span>
   <div class="axes-term" :class="'ax'+m">
    <strong>{{title}}</strong>
    <div class="axes-numbers" :style="{'--cols':nums[0].length}">
      <template v-for="(row,i) in nums" :key="i">
       <button v-for="(v,j) in row" :key="j" :class="{marked:m===0?i===ri:m===1?j===ci:i===ri&&j===ci}" @click="choose(m,i,j)" :aria-label="title+'，第 '+(i+1)+' 行第 '+(j+1)+' 列，值 '+v">{{v}}</button>
      </template>
    </div>
    <small>{{shape}}</small>
   </div>
  </template>
 </div>
 <div class="tf-foot"><span>沿 <b>{{part[3]}}</b> 求和</span><b class="axes-calc" aria-live="polite">{{calc}} = {{part[2][2][ri][ci]}}</b></div>
 <div class="figure-readout"><span>{{part[4]}}</span></div>
</figure>
<figure v-else-if="name==='likelihood'" class="lesson-figure tfig">
 <figcaption><div><Icon name="progress"/>同一批观测，两个最优点</div><button class="mini" @click="trials=3;hits=2"><Icon name="reset" :size="14"/>复位</button></figcaption>
 <div class="like-chart dotted">
  <svg viewBox="0 0 520 190" role="img" aria-label="抛硬币数据的相对似然曲线与 Beta 先验下的相对后验密度曲线">
   <path d="M26 16V156H494" stroke="var(--line2)" stroke-width="2" fill="none"/>
   <g v-for="(color,i) in ['var(--blue)','var(--green)']" :key="i">
    <polyline :points="coords(i)" :stroke="color" fill="none" stroke-width="3"/>
    <line :x1="26+468*peak(i)" :x2="26+468*peak(i)" y1="20" y2="156" stroke-width="1.6" :stroke="color" stroke-dasharray="4 4"/>
    <circle :cx="26+468*peak(i)" cy="20" r="5" :fill="color"/>
   </g>
   <text v-for="i in [0,.25,.5,.75,1]" :key="i" :x="26+468*i" y="180" text-anchor="middle">{{i}}</text>
  </svg>
 </div>
 <div class="lab-sliders">
  <label>试验次数 <b>{{trials}}</b><input type="range" min="1" max="24" v-model.number="trials" @input="hits=Math.min(hits,Number($event.target.value))"></label>
  <label>出现正面 <b>{{hits}}</b><input type="range" min="0" :max="trials" v-model.number="hits"></label>
 </div>
 <div class="tf-caption">横轴是候选正面概率。纵轴分别按各自峰值缩放到 1，只比较峰的位置。</div>
 <div class="figure-readout"><b style="color:var(--blue)">似然峰 MLE {{f(peak(0))}}</b><strong>Beta(2,2) 后验峰 {{f(peak(1))}}</strong></div>
</figure>
<figure v-else-if="name==='softmax'" class="lesson-figure tfig">
 <figcaption><div><Icon name="sliders"/>从分数到梯度</div>
 <button class="mini" @click="z=[Math.log(2),0,0];t=1;target=1;smooth=0"><Icon name="reset" :size="14"/>复位</button></figcaption>
 <div class="sm-chart">
   <small>类别</small><small>分数 z</small><small>预测概率</small><small>目标</small><small>分数梯度</small>
   <template v-for="(v,i) of probs" :key="i">
    <button :aria-pressed="target===i" :aria-label="'真实类别 '+i" @click="target=i">{{i}}</button>
    <label><input type="range" :aria-label="'类别 '+i+' 的分数'" min="-3" max="3" step="any" v-model.number="z[i]">{{f(z[i])}}</label>
    <div><i :style="{width:100*v+'%'}"></i><span>{{f(v)}}</span></div>
    <span>{{f(label[i])}}</span>
    <b :class="{minus:v<label[i]}">{{f((v-label[i])/t)}}</b>
   </template>
 </div>
 <div class="lab-sliders">
  <label>温度 T <b>{{t.toFixed(2)}}</b><input type="range" min=".25" max="3" step=".05" v-model.number="t"></label>
  <label>标签平滑 ε <b>{{smooth.toFixed(2)}}</b><input type="range" min="0" max=".6" step=".05" v-model.number="smooth"></label>
 </div>
 <div class="figure-readout"><span>点类别选真实标签，拖动分数。负梯度表示下降一步会提高该分数。</span><strong>交叉熵 {{loss.toFixed(4)}}</strong></div>
</figure>
<figure v-else-if="name==='divergence'" class="lesson-figure tfig">
  <figcaption><div><Icon name="sliders"/>把两份分布交换方向</div><button class="mini" @click="swap">交换 P 与 Q</button></figcaption>
  <div class="dist-box"><div v-for="(v,i) in [p,q]" :key="i"><b>{{i?'Q':'P'}}</b><div><span :style="{width:v*100+'%'}"></span></div><small>{{v.toFixed(2)}} / {{(1-v).toFixed(2)}}</small></div></div>
  <div class="lab-sliders">
    <label>第一类 P <b>{{p.toFixed(2)}}</b><input type="range" min=".01" max=".99" step=".01" v-model.number="p"></label>
    <label>第一类 Q <b>{{q.toFixed(2)}}</b><input type="range" min=".01" max=".99" step=".01" v-model.number="q"></label>
  </div>
  <div class="tf-foot"><span>H(P) <b>{{f(ent(p,p))}}</b></span><span>H(P,Q) <b>{{f(ent(p,q))}}</b></span></div>
  <div class="figure-readout"><strong>KL(P ‖ Q)　{{div(p,q).toFixed(5)}}</strong><span>KL(Q ‖ P)　{{div(q,p).toFixed(5)}}</span></div>
</figure>
<figure v-else-if="name==='roc'" class="lesson-figure tfig">
 <figcaption><div><Icon name="sliders"/>阈值会改变什么</div>
  <select v-model="source" aria-label="选择预测来源"><option value="toy">四行手算</option><option value="linear">折外 · 逻辑回归</option><option value="product">折外 · 加乘积项</option><option value="tree">折外 · 决策树</option></select>
 </figcaption>
 <div class="roc-wrap">
  <div class="confusion">
    <small>真实 ↓</small><small>预测正</small><small>预测负</small>
    <small>正</small><b>TP {{cur.tp}}</b><b class="err">FN {{cur.fn}}</b>
    <small>负</small><b class="err">FP {{cur.fp}}</b><b>TN {{cur.tn}}</b>
  </div>
  <svg class="roc-chart" viewBox="0 0 270 215" role="img" aria-label="ROC 曲线，横轴为假正例率，纵轴为真正例率">
    <path d="M35 22 V177 H250" fill="none" stroke="var(--line2)" stroke-width="2"/>
    <path d="M35 177 L250 22" stroke="var(--line2)" stroke-dasharray="5 4" stroke-width="2"/>
    <polyline :points="roc" fill="none" stroke="var(--green)" stroke-width="3"/>
    <text x="9" y="14">TPR</text><text x="5" y="36">1</text><text x="13" y="182">0</text><text x="122" y="202">FPR</text><text x="244" y="202">1</text>
    <circle :cx="35+215*cur.fpr" :cy="177-155*cur.recall" r="6" fill="var(--amber)" stroke="var(--panel)" stroke-width="2"/>
  </svg>
 </div>
 <div class="lab-sliders"><label>判正阈值 <b>{{cutoff.toFixed(2)}}</b><input type="range" min="0" max="1" step=".01" v-model.number="cutoff"></label></div>
 <div class="tf-foot"><span>精确率 <b>{{f(cur.precision)}}</b></span><span>召回率 <b>{{f(cur.recall)}}</b></span><span>F1 <b>{{f(cur.f1)}}</b></span><span>AUC <b>{{source==='toy'?'0.750':f(measurements.metrics[source].auc)}}</b></span></div>
 <div class="figure-readout"><span>{{source==='toy'?'正例分数 0.9、0.4，负例 0.7、0.3。':'5 折分组验证，640 行折外分数。'}}</span><strong>准确率 {{f(cur.acc)}}</strong></div>
</figure>
<figure v-else-if="name==='tree'" class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>在哪两个点之间切开</div><button class="mini" @click="cut=2">复位</button></figcaption>
 <div class="tree-points dotted">
   <div class="point-row"><template v-for="(v,i) in treeY" :key="i">
    <div><b :class="{yes:v}">{{v}}</b><small>x = {{i+1}}</small></div>
    <button v-if="i<treeY.length-1" :aria-label="'切点 '+(i+1.5)" :aria-pressed="cut===i+1" @click="cut=i+1"></button>
   </template></div>
   <div class="branch-rows"><div v-for="(b,i) in branches" :key="i"><small>{{i?'右叶':'左叶'}} · {{b.length}} 项</small><b>正例 {{b.reduce((a,c)=>a+c)}}　Gini {{f(impurity(b))}}</b></div></div>
 </div>
 <div class="figure-readout"><span>点虚线换切点。当前左叶满足 x ≤ {{cut+.5}}。</span><strong>不纯度下降 {{gain.toFixed(4)}}</strong></div>
</figure>
</template>

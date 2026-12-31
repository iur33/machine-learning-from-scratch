<script setup>
import {computed,ref} from 'vue'
import Icon from './Icon.vue'
const count=ref(2),index=ref(3),skip=ref(true),deriv=ref(.2)
const adj=computed(()=>(skip.value?1:0)+deriv.value)
</script>
<template>
<figure class="lesson-figure tfig">
 <figcaption><div><Icon name="layers"/>从一个输出追到原始位置</div><div class="switcher">
 <button v-for="i in 3" :key="i" :aria-pressed="count===i" @click="count=i">{{i}} 层</button></div></figcaption>
 <div class="field-lab dotted">
  <div v-for="k in count+1" :key="k" class="field-row">
   <small>{{k===1?'输入':'第 '+(k-1)+' 层'}}</small>
   <button v-for="j in 9" :key="j" :class="{used:Math.abs(j-1-index)<=count+1-k,middle:index===j-1&&k===count+1}" :aria-label="'追踪第 '+j+' 个输出'" @click="index=j-1">{{j}}</button>
  </div>
 </div>
 <div class="tf-caption">核宽 3，步幅 1，两边各补 1 个零。点位置更换输出。绿色覆盖实际输入，理论感受野宽 {{1+2*count}}。</div>
 <div class="tf-foot"><span>局部支路 F′ = <b>{{deriv}}</b></span><label><input type="checkbox" v-model="skip">保留恒等跳连</label></div>
 <div class="lab-sliders"><label>一维导数示例 <input type="range" v-model.number="deriv" min="-1" max="1" step=".1"></label></div>
 <div class="figure-readout"><span>每层相同局部导数，沿 {{count}} 层回传</span><strong>({{skip?1:0}} + {{deriv}}) ^ {{count}} = {{(adj**count).toFixed(3)}}</strong></div>
</figure>
</template>

<script setup>
import {ref,computed} from 'vue'
import {book} from '../notebook'
import {chapters} from '../chapters'
import Icon from './Icon.vue'
const route=ref(0)
const paths=[
 ['先学 LoRA','从低秩分支开始，沿着输入、损失和采样，读到后训练实验。',[
   ['01','低秩适配','lora axes bp'],
   ['02','注意力与语言模型','softmax attention heads mask block gpt'],
   ['03','监督微调与显存','sft amp quant memory'],
   ['04','从概率到策略','kl mdp pg gae ppo'],
   ['05','对齐与复盘','dpo grpo design ablation alignment']
 ]],
 ['系统学习','每章先读一节，再按左侧目录深入。这里列出推荐的起点和章末任务。',[
   ['01','数学与机器学习','axes prob softmax kl metric trees'],
   ['02','神经网络与训练','activations bp adam schedule norm mlp'],
   ['03','空间与序列','cnn rnn gates'],
   ['04','构建 Transformer','attention heads mask rope block flash'],
   ['05','语言模型与推理','tokenizer gpt decode cache minigpt moe'],
   ['06','微调与训练系统','sft lora amp quant memory'],
   ['07','强化学习基础','mdp bellman td pg gae'],
   ['08','后训练与对齐','ppo rlhf dpo grpo stability evaluation'],
   ['09','项目与诊断','design ablation alignment debug interview']
 ]],
 ['面试复盘','先讲出问题、对照和证据，再按答不清的地方回查原理。',[
   ['01','先讲一次实验','interview design evaluation'],
   ['02','手写与排错','attention mask cache lora'],
   ['03','监督与偏好','sft kl rlhf dpo'],
   ['04','在线采样与训练','gae ppo grpo stability'],
   ['05','回到原始结果','ablation alignment debug']
 ]]
]
const path=computed(()=>paths[route.value])
const start=computed(()=>chapters[path.value[2][0][2].split(' ')[0]])
</script>
<template>
 <div class="path-box">
  <div class="path-buttons" role="group" aria-label="阅读路线">
   <button v-for="([title],i) in paths" :key="title" :aria-pressed="route===i" @click="route=i"><Icon :name="['layers','book','compass'][i]" :size="17"/>{{title}}</button>
  </div>
  <p>{{path[1]}}</p>
  <ol class="path-nodes">
   <li v-for="([n,title,line],i) in path[2]" :key="i">
    <div class="pn-count">{{n}}</div>
    <div><b>{{title}}</b>
      <div class="pn-links">
        <a v-for="id in line.split(' ')" :key="id" :href="'#'+id" :title="chapters[id].title"><Icon name="check" v-if="book.done[id]" :size="13"/><span>{{chapters[id].no}}</span>{{chapters[id].short}}</a>
      </div>
    </div>
   </li>
  </ol>
  <div class="path-actions">
    <a class="btn primary" :href="'#'+start.id">开始读 {{start.no}} <Icon name="arrow" :size="17"/></a>
    <a v-if="book.started" class="path-more" :href="'#'+book.last">继续 {{chapters[book.last].no}} · {{chapters[book.last].short}}</a>
    <a v-else class="path-more" href="#attention/ide">试做 Self-Attention <Icon name="code" :size="17"/></a>
  </div>
 </div>
</template>

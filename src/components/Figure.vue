<script setup>
import questions from '../../.generated/quiz.json'
import {book} from '../notebook'
import LanguageFigures from './LanguageFigures.vue'
import TransformerFigures from './TransformerFigures.vue'
import TuneFigures from './TuneFigures.vue'
import PolicyFigures from './PolicyFigures.vue'
import AlignFigures from './AlignFigures.vue'
import ProjectFigures from './ProjectFigures.vue'
import CaseFigures from './CaseFigures.vue'
import AffineFigure from './AffineFigure.vue'
import BasicsFigures from './BasicsFigures.vue'
import DeepFigures from './DeepFigures.vue'
import TrainingFigures from './TrainingFigures.vue'
import SkipFigures from './SkipFigures.vue'
import SequenceFigures from './SequenceFigures.vue'
import GuideFigures from './GuideFigures.vue'
import SourceIndex from './SourceIndex.vue'
import Icon from './Icon.vue'
import AttentionFigures from './AttentionFigures.vue'
import LoraFigures from './LoraFigures.vue'
defineProps({topic:String,name:String,caption:Object})
</script>
<template>
  <div v-if="name==='questions'" class="self-check">
    <div class="check-title"><Icon name="light"/>合上笔记，试着回答 <small>即时反馈</small></div>
    <div v-for="(q,i) of questions[topic]" :key="i">
      <b>{{i+1}}. {{q[0]}}</b>
      <div class="choices">
        <button v-for="(opt,k) of q[1]" :key="k" :aria-pressed="book.quiz[topic+i]===k" :class="{right:book.quiz[topic+i]===k&&k===q[2],wrong:book.quiz[topic+i]===k&&k!==q[2]}" @click="book.quiz[topic+i]=k">{{'ABC'[k]}}　{{opt}}</button>
      </div>
      <p v-if="book.quiz[topic+i]!=null" role="status"><strong>{{book.quiz[topic+i]===q[2]?'回答正确。':'再想一步。'}}</strong>{{q[3]}}</p>
    </div>
  </div>
  <TuneFigures v-else-if="['shift','precision','quant','memory'].includes(name)" :name="name"/>
  <PolicyFigures v-else-if="['route','bellman','gae','bandit'].includes(name)" :name="name"/>
  <AlignFigures v-else-if="['clip','actors','paths','groups','passk','margin'].includes(name)" :name="name"/>
  <ProjectFigures v-else-if="['workflow','checkpoints','tunechart','diagnose','preferences','sampling','results'].includes(name)" :name="name"/>
  <CaseFigures v-else-if="['triage','viva'].includes(name)" :name="name"/>
  <AffineFigure v-else-if="name==='affine'||name==='affine-grad'" :key="name" :name="name"/>
  <BasicsFigures v-else-if="['likelihood','softmax','divergence','roc','tree'].includes(name)" :name="name"/>
  <DeepFigures v-else-if="['activations','graph','canyon','norm','conv','rnn','memorypath'].includes(name)" :name="name"/>
  <TrainingFigures v-else-if="['schedule','learncurve'].includes(name)" :name="name"/>
  <SkipFigures v-else-if="['field'].includes(name)" :name="name"/>
  <SequenceFigures v-else-if="['embedding','windows','targets'].includes(name)" :name="name"/>
  <SourceIndex v-else-if="name==='references'"/>
  <GuideFigures v-else-if="['map'].includes(name)" :name="name"/>
  <LanguageFigures v-else-if="['bpe','cache','moe','decode'].includes(name)" :name="name"/>
  <TransformerFigures v-else-if="['split','visibility','rope','residual','flash'].includes(name)" :name="name"/>
  <AttentionFigures v-else-if="topic==='attention'" :name="name"/>
  <LoraFigures v-else-if="topic==='lora'" :name="name"/>
  <p v-if="caption" class="figure-notes"><strong>图 {{caption.number}} · 初始示例</strong>{{caption.body}}</p>
</template>

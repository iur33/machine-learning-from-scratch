<script setup>
import {computed,ref} from 'vue'
import {book} from '../notebook'
import {getChapter,groups} from '../chapters'
import Icon from './Icon.vue'

const selected=ref(book.started?book.last:'attention')
const lesson=computed(()=>getChapter(selected.value))
const notes=computed(()=>lesson.value.sections.find(section=>section.id==='sources').parts)
</script>
<template>
  <div class="source-library">
    <div class="source-choice">
      <label for="source-topic"><Icon name="book" :size="16"/>按节查来源</label>
      <select id="source-topic" v-model="selected">
        <optgroup v-for="g in groups" :key="g.no" :label="g.no+'　'+g.label">
          <option v-for="s in g.items" :key="s.id" :value="s.id">{{s.no}}　{{s.short}}</option>
        </optgroup>
      </select>
    </div>
    <div class="prose source-notes" aria-live="polite">
      <div v-for="(part,i) in notes" :key="i" v-html="part.html"></div>
      <a class="source-open" :href="'#'+selected">读 {{lesson.no}}　{{lesson.short}} <Icon name="arrow" :size="15"/></a>
    </div>
  </div>
</template>

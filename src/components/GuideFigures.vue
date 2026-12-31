<script setup>
import {book} from '../notebook'
import {chapters,groups,topics} from '../chapters'
import Icon from './Icon.vue'
</script>
<template>
 <nav class="path-box" aria-label="全书目录">
  <a v-if="book.started" class="path-more" :href="'#'+book.last">继续阅读 {{chapters[book.last].no}}　{{chapters[book.last].short}} <Icon name="arrow" :size="16"/></a>
  <ol class="path-nodes">
   <li v-for="{no,label,items} in groups" :key="no">
    <div class="pn-count">{{no.padStart(2,'0')}}</div>
    <div><b>{{label}}</b>
      <div class="pn-links">
        <a v-for="item in items" :key="item.id" :href="'#'+item.id" :title="item.title">
          <Icon name="check" v-if="book.done[item.id]" :size="13"/><span>{{item.no}}</span>{{item.short}}
        </a>
      </div>
    </div>
   </li>
  </ol>
  <div class="path-actions">
    <a class="btn primary" :href="'#'+topics[0].id">从 {{topics[0].no}} 开始 <Icon name="arrow" :size="17"/></a>
  </div>
 </nav>
</template>

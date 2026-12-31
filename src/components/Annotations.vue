<script setup>
import {computed,ref,watch,nextTick,onMounted,onBeforeUnmount} from 'vue'
import {book,tell,unavailable,maxBody,maxQuote} from '../notebook'
import {chapters} from '../chapters'
import {indexArticle} from '../annotations'
import Icon from './Icon.vue'

const props=defineProps({chapter:String,blocked:Boolean})
const emit=defineEmits(['jump'])
const dialog=ref(null),input=ref(null),floating=ref(null),fallback=ref([])
const mode=ref(''),current=ref(null),body=ref(''),query=ref(''),confirming=ref('')
const open=computed(()=>!!mode.value)
const records=computed(()=>book.annotations.filter(n=>n.chapter===props.chapter))
function label(n){
  const c=chapters[n.chapter],s=c.sections.find(s=>s.id===n.section)
  return (c.no==='00'?'':c.no+' ')+c.short+(s?' · '+s.title:'')
}
const filtered=computed(()=>{
  const term=query.value.trim().toLowerCase()
  return book.annotations.filter(n=>[label(n),n.quote,n.body].some(v=>v.toLowerCase().includes(term)))
})
const article=()=>document.querySelector('#reading article')
let highlighted=[],observer,delay,flash,returnTo,selection,mouseDown=false
const supportsInk=()=>!!(window.CSS?.highlights&&window.Highlight)
function clearInk(){
  clearTimeout(flash)
  if(supportsInk()){
    CSS.highlights.delete('reader-notes')
    CSS.highlights.delete('reader-focus')
  }
  fallback.value=[]
  highlighted=[]
}
function drawFallback(){
  if(supportsInk()||!highlighted.length)return
  fallback.value=highlighted.flatMap(h=>h.spans.flatMap(s=>[...s.getClientRects()].filter(r=>r.height&&r.width&&r.bottom>0&&r.top<innerHeight)
    .map(r=>({left:r.left+'px',top:r.top+'px',width:r.width+'px',height:r.height+'px'}))))
}
function paint(){
  clearInk()
  const root=article()
  if(!root||!records.value.length)return
  const index=indexArticle(root)
  for(const entry of records.value){
    const hit=index.locate(entry)
    if(hit)highlighted.push({...hit,entry})
  }
  if(supportsInk())CSS.highlights.set('reader-notes',new Highlight(...highlighted.flatMap(h=>h.spans)))
  else drawFallback()
}
function connect(){
  observer?.disconnect()
  paint()
  const root=article()
  if(!root||!records.value.length)return
  // Editing replaces a live code block. Reattach notes when its text returns.
  observer=new MutationObserver(paint)
  root.querySelectorAll('.listing.example').forEach(el=>observer.observe(el,{childList:true,subtree:true,characterData:true}))
}
watch([()=>props.chapter,records],connect,{flush:'post'})
function reveal(id){
  paint()
  const hit=highlighted.find(h=>h.entry.id===id)
  if(!hit){tell('这段原文可能有改动，摘录仍保存在“我的批注”里。');return}
  const start=hit.range.startContainer.parentElement
  for(const el of article().querySelectorAll('details'))if(el.contains(start))el.open=true
  start.scrollIntoView({block:'nearest',inline:'center'})
  const box=hit.spans[0].getBoundingClientRect()
  window.scrollBy(0,box.top-innerHeight*.4)
  if(supportsInk()){
    CSS.highlights.set('reader-focus',new Highlight(...hit.spans))
    flash=setTimeout(()=>CSS.highlights.delete('reader-focus'),2200)
  }else drawFallback()
}
function hide(){floating.value=null;selection=null}
function position(){
  if(!selection)return
  const rects=[...selection.getClientRects()].filter(r=>r.width>0&&r.height>0&&r.bottom>64&&r.top<innerHeight)
  if(!rects.length){floating.value=null;return}
  const a=rects[0],b=rects.at(-1),below=(innerWidth<700||a.top<123)&&b.bottom<innerHeight-68
  const place=below?b:a
  const top=Math.min(innerHeight-56,Math.max(66,below?b.bottom+14:a.top-50))
  const left=Math.max(64,Math.min(innerWidth-64,place.left+place.width/2))
  floating.value={top:top+'px',left:left+'px'}
}
function readSelection(){
  if(mouseDown||props.blocked||open.value)return hide()
  const s=window.getSelection(),root=article()
  if(!root||!s?.rangeCount||s.isCollapsed)return hide()
  const r=s.getRangeAt(0)
  if(!root.contains(r.commonAncestorContainer)||!r.toString().trim())return hide()
  const parent=r.commonAncestorContainer.nodeType===1?r.commonAncestorContainer:r.commonAncestorContainer.parentElement
  if(parent.closest('button,textarea,input,select,.lesson-figure,.tex,.code-header,.end,.book-imprint,.lesson-meta'))return hide()
  if(!indexArticle(root).capture(r))return hide()
  selection=r.cloneRange()
  position()
}
function queueSelection(){
  // Touch handles and keyboard selections can change several times in a row.
  clearTimeout(delay)
  if(!mouseDown)delay=setTimeout(readSelection,25)
}
function start(e){
  if(e.target.closest('[data-annotate]'))return
  mouseDown=e.pointerType==='mouse'
  hide()
}
function finish(){mouseDown=false;queueSelection()}
function scroll(){if(selection)position();if(highlighted.length)drawFallback()}
function write(){
  const anchor=selection&&indexArticle(article()).capture(selection)
  if(!anchor)return hide()
  if(anchor.quote.length>maxQuote){tell('选文较长，请分段批注，每次最多选 '+maxQuote+' 个字。');return}
  const existing=highlighted.find(h=>h.entry.quote===anchor.quote&&h.range.compareBoundaryPoints(Range.START_TO_START,selection)===0)
  edit(existing?.entry||{...anchor,chapter:props.chapter,body:''})
}
function onClick(e){
  if(open.value||props.blocked||e.button||!highlighted.length||!article()?.contains(e.target))return
  if(e.target.closest('button,textarea,input,select,summary')||!window.getSelection()?.isCollapsed)return
  for(const h of highlighted){
    if(h.spans.some(s=>[...s.getClientRects()].some(r=>r.left<=e.clientX&&e.clientX<=r.right&&r.top<=e.clientY&&e.clientY<=r.bottom))){
      e.preventDefault();e.stopPropagation();edit(h.entry);return
    }
  }
}
async function show(which){
  hide()
  if(!open.value)returnTo=document.activeElement
  window.getSelection()?.removeAllRanges()
  mode.value=which
  confirming.value=''
  await nextTick()
  if(!dialog.value||!open.value)return
  if(!dialog.value.open)dialog.value.showModal()
  document.documentElement.classList.add('has-dialog')
  dialog.value.scrollTop=0
  if(which==='edit')input.value?.focus({preventScroll:true})
}
function list(){
  query.value=''
  show('list')
}
function edit(n){
  current.value={...n}
  body.value=n.body
  show('edit')
}
function close(){
  if(!open.value)return
  mode.value=''
  dialog.value.close()
  document.documentElement.classList.remove('has-dialog')
  if(returnTo?.isConnected)returnTo.focus({preventScroll:true})
}
function cancel(){
  if(confirming.value){confirming.value='';return}
  if(mode.value==='edit'&&body.value.trim()!==current.value.body){confirming.value='discard';return}
  close()
}
function jump(n){
  close()
  emit('jump',n)
}
function save(){
  if(!body.value.trim())return
  const n=current.value
  const id=n.id||Date.now().toString(36)+'-'+Math.random().toString(36).slice(2)
  book.annotations=[{...n,id,body:body.value.trim()},...book.annotations.filter(a=>a.id!==id)]
  close()
  nextTick(()=>tell(unavailable.value?'批注暂存在本页，请在关闭前导出备份。':n.id?'批注已更新':'批注已保存，点高亮文字可修改。'))
}
function remove(){
  book.annotations=book.annotations.filter(n=>n.id!==current.value.id)
  close()
  tell('批注已删除')
}
function hotkey(e){
  if(e.isComposing)return
  if(e.key==='Escape'&&!open.value&&selection){hide();window.getSelection()?.removeAllRanges();return}
  if((e.metaKey||e.ctrlKey)&&e.key==='Enter'&&mode.value==='edit'&&!confirming.value){
    e.preventDefault();save()
  }
}
function reset(){
  hide()
  if(open.value)close()
}
watch(()=>props.blocked,hide)
const events=[
  ['selectionchange',queueSelection],['pointerdown',start],['pointerup',finish],['pointercancel',finish],
  ['click',onClick],['keydown',hotkey],['scroll',scroll]
]
onMounted(()=>{
  connect()
  for(const [type,fn] of events)document.addEventListener(type,fn,true)
  window.addEventListener('resize',scroll)
  window.addEventListener('blur',finish)
})
onBeforeUnmount(()=>{
  for(const [type,fn] of events)document.removeEventListener(type,fn,true)
  window.removeEventListener('resize',scroll)
  window.removeEventListener('blur',finish)
  clearTimeout(delay);observer?.disconnect();clearInk()
})
defineExpose({list,open,reveal,reset})
</script>

<template>
  <i v-for="(rect,i) in fallback" :key="i" class="ink-fallback" :style="rect" aria-hidden="true"></i>
  <button v-if="floating" class="annotation-action" :style="floating" data-annotate @pointerdown.prevent @mousedown.prevent @click.stop="write">
    <Icon name="edit" :size="16"/>写批注
  </button>
  <dialog ref="dialog" class="pop annotations" aria-labelledby="annotation-title" @cancel.prevent="cancel" @click.self="cancel">
    <div v-if="mode" class="pop-body">
      <div class="pop-head">
        <span id="annotation-title"><Icon name="notes" :size="20"/>{{mode==='list'?'我的批注':current.id?'编辑批注':'写批注'}}</span>
        <button class="iconbtn" aria-label="关闭批注" @click="cancel"><Icon name="close"/></button>
      </div>
      <template v-if="mode==='edit'">
        <small class="note-location">{{label(current)}}</small>
        <blockquote>{{current.quote}}</blockquote>
        <textarea ref="input" v-model="body" rows="4" :maxlength="maxBody" data-note-input aria-label="批注内容" placeholder="写下疑问或自己的理解…" />
        <div v-if="confirming" class="note-controls">
          <button class="btn" @click="confirming=''">继续编辑</button>
          <button class="btn note-danger" data-note-confirm @click="confirming==='delete'?remove():close()">{{confirming==='delete'?'确认删除':'放弃修改'}}</button>
        </div>
        <div v-else class="note-controls">
          <button v-if="current.id" class="mini note-danger" data-note-delete @click="confirming='delete'">删除</button>
          <small v-else>仅在本地保存</small>
          <button class="btn" @click="cancel">取消</button>
          <button class="btn primary" data-note-save @click="save" :disabled="!body.trim()"><Icon name="check" :size="16"/>保存批注</button>
        </div>
      </template>
      <template v-else>
        <p>选中正文或代码，点「写批注」。点高亮文字就能修改。批注保存在本地，换设备前请在「学习进度」导出备份。</p>
        <label v-if="book.annotations.length" class="find"><Icon name="search"/><input type="search" v-model="query" aria-label="搜索批注" placeholder="搜索原文、批注或章节"></label>
        <div class="note-count">{{query?'匹配':'全部'}} {{filtered.length}} 条</div>
        <div v-for="n in filtered" :key="n.id" data-note-item>
          <small>{{label(n)}}</small>
          <button class="note-excerpt" data-note-jump @click="jump(n)">{{n.quote}}</button>
          <div class="note-text">{{n.body}}</div>
          <div class="note-links">
            <button class="mini" @click="edit(n)"><Icon name="edit" :size="15"/>编辑</button>
            <button class="mini" @click="jump(n)">回到原文<Icon name="arrow" :size="15"/></button>
          </div>
        </div>
        <p v-if="!filtered.length">{{query?'没有匹配的批注。':'你写下的第一条批注会出现在这里。'}}</p>
      </template>
    </div>
  </dialog>
</template>

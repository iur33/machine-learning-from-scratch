<script setup>
import {ref,computed,onMounted,onUnmounted,nextTick,watch} from 'vue'
import {chapters,topics,groups,getChapter} from './chapters'
import {book,activate,ids,copyText,backup,restore,importVerification,download,labs,tell,unavailable,note} from './notebook'
import {exercises} from './exercises'
import Icon from './components/Icon.vue'
import {version} from '../package.json'
const repo='https://github.com/iur33/machine-learning-from-scratch'
import Figure from './components/Figure.vue'
import Workspace from './components/Workspace.vue'
import InlinePython from './components/InlinePython.vue'
import {nativeTorch} from './torch'

const props=defineProps({initial:{type:String,default:'guide'},annotationTool:Object})
const chapter=ref(props.initial), selected=ref(''), taskId=ref(''), modal=ref('')
const annotations=ref(null)
let pendingNote
function locateNote(n){
  pendingNote=n
  go(url(n.chapter,n.section))
}
const panel=ref(null), searchBox=ref(null), inputFile=ref(null), moduleReport=ref(null), nav=ref(null)
const term=ref(''), chosen=ref(0), reading=ref(0), scrolled=ref(false)
const course=computed(()=>getChapter(chapter.value))
const currentGroup=computed(()=>course.value.no==='00'?chapters[book.last].no[0]:course.value.no[0])
const expanded=ref(currentGroup.value)
const showing=ref('')
const webDownload=ref(false)
const sectionNum=computed(()=>topics.findIndex(c=>c.id===chapter.value))
const previousLesson=computed(()=>topics[sectionNum.value-1])
const parentTopics=computed(()=>course.value.pre.map(id=>chapters[id]).filter(Boolean))
const taskOf=id=>exercises[id]||[]
const taskPage=id=>url(taskOf(id).length?id:topics[0].id,'ide')
function toggleGroup(n){expanded.value=expanded.value===n?'':n}
function status(g){return g.items.filter(t=>book.done[t.id]).length}
const total=computed(()=>topics.filter(t=>book.done[t.id]).length)
const ide=computed(()=>!!taskId.value)
const isGuide=computed(()=>course.value.no==='00')
const url=(id,part='')=>'#'+id+(part?'/'+part:'')
const next=computed(()=>topics[sectionNum.value+1]||chapters.guide)
const scaleValues=[.92,1,1.1,1.2]
const flat=Object.values(chapters).flatMap(c=>[
  {title:c.title,short:c.short,desc:c.lead,group:c.no,href:url(c.id),meta:c.group},
  ...c.sections.map(s=>({title:s.title,desc:s.text,group:c.no,href:url(c.id,s.id),meta:c.title})),
  ...(exercises[c.id]||[]).map(t=>({title:t.label,desc:t.goal,group:'代码',href:url(c.id,'ide/'+t.id),meta:c.title}))
])
const hits=computed(()=>{
  const q=term.value.normalize('NFKC').trim().toLowerCase()
  const compact=v=>v.toLowerCase().replace(/[\s_-]+/g,'')
  const name=compact(q)
  if(!q)return [...new Set([book.last,'guide',...topics.map(t=>t.id)])].slice(0,8).map(id=>flat.find(s=>s.href==='#'+id)).filter(Boolean).concat(flat.filter(v=>v.group==='代码'&&v.href.startsWith('#'+book.last+'/')))
  return flat.map(r=>{
    const i=r.desc.toLowerCase().indexOf(q)
    const direct=!r.href.includes('/')
    const exact=direct&&(q===r.group||q==='#'+r.href.slice(1)||q===r.href.slice(1)||r.short.toLowerCase()===q)
    const titleHit=r.title.toLowerCase().includes(q)||(name&&compact(r.title).includes(name))
    const rank=exact?-2:direct&&(titleHit||(r.group+' '+r.short).toLowerCase().includes(q))?-1:
      titleHit?0:i>=0?1:r.meta.toLowerCase().includes(q)?2:3
    const start=Math.max(0,i-20)
    return {...r,rank,desc:(start?'…':'')+r.desc.slice(start,start+88)}
  }).filter(v=>v.rank<3).sort((a,b)=>a.rank-b.rank)
})
const isMac=ref(false)
let previous
function close(){
  modal.value=''
  panel.value?.close()
  document.documentElement.classList.remove('has-dialog')
  if(previous?.isConnected)previous.focus({preventScroll:true})
}
async function show(which){
  if(modal.value==='menu')close()
  previous=document.activeElement
  modal.value=which;term.value='';chosen.value=0;showing.value=currentGroup.value
  await nextTick()
  if(!panel.value.open)panel.value.showModal()
  document.documentElement.classList.add('has-dialog')
  panel.value.scrollTop=0
  if(which==='search')searchBox.value.focus()
}
function choose(index){
  chosen.value=Math.max(0,Math.min(hits.value.length-1,index))
  nextTick(()=>panel.value?.querySelector('.result.chosen')?.scrollIntoView({block:'nearest'}))
}
function keys(e){
  if(annotations.value?.open||e.isComposing)return
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){
    e.preventDefault()
    if(modal.value==='search')close()
    else show('search')
  }
  if(!modal.value)return
  if(e.key==='Escape'){e.preventDefault();close();return}
  if(modal.value==='search'&&e.target===searchBox.value&&!e.isComposing){
    if(['ArrowUp','ArrowDown','Enter'].includes(e.key))e.preventDefault()
    if(e.key==='ArrowUp')choose(chosen.value-1)
    if(e.key==='ArrowDown')choose(chosen.value+1)
    if(e.key==='Enter'&&hits.value[chosen.value])go(hits.value[chosen.value].href)
  }
}
function go(hash){
  if(modal.value)close()
  if(location.hash===hash)follow()
  else location.hash=hash.slice(1)
}
function links(e){
  const wrap=e.target.closest('[data-wrap]')
  if(wrap){
    const listing=wrap.closest('.listing')
    const on=listing.classList.toggle('wrapping')
    wrap.setAttribute('aria-pressed',String(on))
    wrap.textContent=on?'取消换行':'自动换行'
    listing.querySelector('pre').scrollLeft=0
    schedule()
    return
  }
  const btn=e.target.closest('[data-copy]')
  if(btn){copyText(btn.closest('.listing,.tex').querySelector('code').textContent);return}
  const a=e.target.closest('a')
  if(!a||e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return
  const dest=a.getAttribute('href')
  if(dest?.startsWith('#')){e.preventDefault();e.stopPropagation();go(dest)}
}
let ticking=false, routeId=0
function update(){
  ticking=false
  const room=document.documentElement.scrollHeight-innerHeight
  reading.value=room>0?Math.min(1,Math.max(0,scrollY/room)):0
  scrolled.value=scrollY>550
  if(ide.value)return
  const parts=[...document.querySelectorAll('article [data-section]')]
  const active=reading.value>.997?parts.at(-1):parts.filter(p=>p.getBoundingClientRect().top<=Math.min(200,innerHeight*.32)).at(-1)
  selected.value=active?.dataset.section||''
}
function schedule(){
  if(!ticking){ticking=true;requestAnimationFrame(update)}
}
let tableSizes
function markWideTables(){
  tableSizes?.disconnect()
  const mark=el=>{
    const wide=el.scrollWidth>el.clientWidth+1
    el.classList.toggle('pan',wide)
    el.tabIndex=wide?0:-1
    if(wide)el.setAttribute('aria-label','表格可横向滚动')
    else el.removeAttribute('aria-label')
  }
  if(typeof ResizeObserver!=='undefined')tableSizes=new ResizeObserver(entries=>{
    for(const e of entries){
      const el=e.target.closest('.table-scroll')
      if(el&&el.isConnected)mark(el)
    }
  })
  for(const el of document.querySelectorAll('.table-scroll')){
    mark(el)
    tableSizes?.observe(el)
    tableSizes?.observe(el.querySelector('table'))
  }
}
async function follow(){
  const visit=++routeId
  annotations.value?.reset()
  const landing=pendingNote
  pendingNote=null
  if(modal.value)close()
  const [id,key,sub]=location.hash.slice(1).split('/')
  chapter.value=Object.hasOwn(chapters,id)?id:(!id&&location.protocol==='file:'&&book.started?book.last:props.initial)
  if(!isGuide.value){book.last=chapter.value;book.started=true}
  expanded.value=currentGroup.value
  const current=course.value
  const tasks=exercises[chapter.value]
  taskId.value=key==='ide'&&tasks?(tasks.some(t=>t.id===sub)?sub:tasks[0].id):''
  document.title=(ide.value?'编程练习 · ':'')+(current.id==='guide'?current.short:current.title)+' · 从零学机器学习'
  document.documentElement.classList.toggle('editing',ide.value)
  await nextTick()
  if(document.fonts?.ready)await Promise.race([document.fonts.ready,new Promise(r=>setTimeout(r,240))])
  if(visit!==routeId)return
  markWideTables()
  const activeLink=nav.value?.querySelector('.lesson-link.on')
  if(activeLink){
    const box=activeLink.getBoundingClientRect()
    if(box.top<98||box.bottom>innerHeight-80)nav.value.scrollTop+=box.top-innerHeight*.45
  }
  const target=current.sections.some(v=>v.id===key)&&!ide.value?document.getElementById(current.id+'-'+key):null
  const example=sub==='tensor'?target?.querySelector('[data-runtime="torch"]'):
    sub==='example'&&target?.querySelector('[data-runtime="python"]')
  if(target)(example||target).scrollIntoView({block:'start'})
  else window.scrollTo(0,0)
  if(landing&&landing.chapter===chapter.value)annotations.value?.reveal(landing.id)
  update()
}
function windowScroll(){window.scrollTo(0,0)}
function mark(id){
  book.done[id]=!book.done[id]
  tell(book.done[id]?'已记录本节独立完成':'已取消完成标记')
}
function changeSize(by){book.scale=scaleValues[Math.max(0,Math.min(3,scaleValues.indexOf(book.scale)+by))];nextTick(schedule)}
async function importBackup(e){
  const file=e.target.files[0];e.target.value=''
  if(!file)return
  try{
    if(file.size>33000000)throw Error()
    const txt=await file.text()
    const data=JSON.parse(txt)
    let message='导入会替换本机的进度和代码草稿。继续吗？'
    if(props.annotationTool){
      message=Object.hasOwn(data,'annotations')?'导入会替换本机的进度、代码草稿和批注。继续吗？':'这是旧版备份。导入会替换进度和代码草稿，已有批注会保留。继续吗？'
    }else if(data.annotations?.length){
      message='网页版只导入进度和代码草稿，批注留在原备份中。确认替换当前学习记录吗？'
    }
    if(!confirm(message))return
    restore(txt)
    if(ide.value){const save=taskId.value;taskId.value='';await nextTick();taskId.value=save}
    tell('学习记录已恢复')
  }catch{tell('备份格式不正确，原内容未改动。')}
}
async function mergeReport(e){
  const file=e.target.files[0]
  e.target.value=''
  if(!file)return
  try{
    if(file.size>16000)throw Error()
    const added=importVerification(await file.text())
    tell(added?'已新增 '+added+' 节模块自测记录。':'这些模块已记录。')
  }catch{tell('请选择 PyTorch 练习生成的模块自测 JSON。原进度未改动。')}
}
function setTheme(){document.documentElement.dataset.theme=book.theme}
onMounted(()=>{
  webDownload.value=import.meta.env.PROD&&/^https?:$/.test(location.protocol)
  activate();setTheme();isMac.value=/Mac|iPhone|iPad/.test(navigator.platform)
  if('scrollRestoration' in history)history.scrollRestoration='manual'
  window.addEventListener('keydown',keys)
  window.addEventListener('hashchange',follow)
  window.addEventListener('scroll',schedule,{passive:true})
  window.addEventListener('resize',schedule)
  follow()
})
watch(()=>book.theme,()=>{if(typeof document!=='undefined')setTheme()})
onUnmounted(()=>{
  tableSizes?.disconnect()
  window.removeEventListener('keydown',keys);window.removeEventListener('hashchange',follow)
  window.removeEventListener('scroll',schedule);window.removeEventListener('resize',schedule)
})
</script>

<template>
<div class="book" @click="links" :style="{'--reading-size':book.scale}">
  <header class="top">
    <div class="bar">
      <button class="iconbtn mobile-menu" aria-label="打开目录" @click="show('menu')"><Icon name="menu" :size="22"/></button>
      <a class="brand" href="#guide"><Icon name="brand" :size="34"/>从零学机器学习</a>
      <nav class="tabs" aria-label="主导航">
        <a :href="url(book.last)" :class="{on:!ide&&!isGuide}">学习手册</a>
        <a :href="taskPage(book.last)" :class="{on:ide}">编程练习</a>
        <a href="#guide" :class="{on:isGuide}">学习指南</a>
      </nav>
      <div class="actions">
        <button v-if="!ide&&scrolled" class="to-top iconbtn" aria-label="回到顶部" @click="windowScroll"><Icon name="down"/></button>
        <button class="lookup" aria-label="搜索章节和练习" @click="show('search')">
          <Icon name="search"/><span>搜索章节</span><kbd>{{isMac?'⌘':'Ctrl'}} K</kbd>
        </button>
        <button v-if="annotationTool&&!ide" class="iconbtn notes-button" data-notes title="我的批注 · 选中文字写批注" aria-label="我的批注" @click="annotations.list()">
          <Icon name="notes" :size="19"/><span>批注</span><i v-if="book.annotations.length"></i>
        </button>
        <button class="iconbtn progress-button" title="学习进度" aria-label="学习进度" @click="show('progress')"><Icon name="progress" :size="19"/></button>
        <button class="iconbtn" :aria-label="book.theme==='dark'?'切换浅色模式':'切换深色模式'" :title="book.theme==='dark'?'浅色模式':'深色模式'" @click="book.theme=book.theme==='dark'?'light':'dark'"><Icon :name="book.theme==='dark'?'sun':'moon'" :size="20"/></button>
      </div>
    </div>
    <div v-if="!ide" class="scrollbar" :style="{transform:'scaleX('+reading+')'}"></div>
  </header>
  <div v-if="unavailable" class="storage-alert">浏览器限制了本地保存，关闭前请 <button @click="show('progress')">{{annotationTool?'导出进度、草稿与批注':'导出进度与草稿'}}</button>。</div>
  <template v-if="!ide">
    <div class="page">
      <aside class="rail" ref="nav">
        <div class="rail-body">
          <div class="rail-label"><Icon name="book" :size="17"/>章节目录</div>
          <div v-for="g of groups" :key="g.no" class="nav-chapter">
            <button class="group-heading" :class="{active:currentGroup===g.no}" :aria-expanded="expanded===g.no" @click="toggleGroup(g.no)"><span>0{{g.no}}</span>{{g.label}}<Icon :name="expanded===g.no?'down':'right'" :size="14"/></button>
            <div v-if="expanded===g.no" class="lesson-list">
              <template v-for="c of g.items" :key="c.id">
                <a :href="url(c.id)" :class="['lesson-link',{on:chapter===c.id}]" :aria-current="chapter===c.id?'page':undefined" :title="c.title"><b>{{c.no}}</b>{{c.short}}<Icon v-if="book.done[c.id]" name="check" :size="14"/></a>
              </template>
              <a v-if="!isGuide&&g.no===currentGroup&&taskOf(chapter).length" :href="taskPage(chapter)" class="drill-link"><Icon name="code" :size="16"/>本节手写练习<span>{{taskOf(chapter).filter(t=>book.checks[t.id]).length}} / {{taskOf(chapter).length}}</span></a>
            </div>
          </div>
          <div class="tools">
            <div class="rail-label">学习工具</div>
            <a href="#notation"><Icon name="matrix"/>符号与维度</a>
            <a href="#setup"><Icon name="terminal"/>运行环境</a>
            <button @click="labs"><Icon name="download"/>PyTorch 练习包</button>
          </div>
          <button class="my-progress" @click="show('progress')">
            <span><Icon name="progress" :size="16"/>学习进度<Icon name="right" :size="14"/></span>
            <i><em :style="{width:100*total/topics.length+'%'}"></em></i>
            <small>独立完成 {{total}} / {{topics.length}} 节</small>
          </button>
        </div>
      </aside>
      <main id="reading" :key="chapter">
        <div class="crumb">
          <a href="#guide">手册</a><Icon name="right" :size="13"/>
          <template v-if="!isGuide"><span>第 {{course.no[0]}} 章　{{course.group}}</span><Icon name="right" :size="13"/><b>{{course.no}}</b></template>
          <b v-else>{{course.short}}</b>
          <a v-if="taskOf(chapter).length" class="tiny-practice" :href="url(chapter,'ide')"><Icon name="code" :size="16"/>练习</a>
          <button @click="show('menu')" class="mobile-outline"><Icon name="list" :size="16"/>本节目录</button>
        </div>
        <article>
          <div class="intro">
            <div class="headline">
              <h1>{{course.label}}<span v-if="course.cn">{{course.cn}}</span></h1>
              <a v-if="taskOf(chapter).length" :href="url(chapter,'ide')" class="btn quiet heroPractice"><Icon name="code" :size="17"/>动手练习</a>
            </div>
            <p v-if="course.id==='guide'" class="book-title-en" lang="en">Machine Learning from Scratch</p>
            <div class="lesson-meta" v-if="!isGuide"><span><Icon name="clock" :size="14"/>阅读约 {{course.minutes}} 分钟</span>
              <span v-if="parentTopics.length">建议先读 <a v-for="p in parentTopics" :key="p.id" :href="url(p.id)" :title="p.title">{{p.no}}</a></span>
              <a href="#guide/progress" title="查看审校与测试范围">审阅稿</a>
            </div>
            <template v-for="(part,j) in course.intro" :key="j">
              <div class="lead" v-if="part.html" v-html="part.html"></div>
              <InlinePython v-else-if="part.example" :example="part.example" @resize="schedule"/>
              <Figure v-else :name="part.widget" :topic="chapter" :caption="part.caption"/>
            </template>
          </div>
          <section class="chapter-block" v-for="(s,i) in course.sections" :key="s.id" :id="chapter+'-'+s.id" :data-section="s.id">
            <h2><span>{{String(i+1).padStart(2,'0')}}</span><a :href="url(chapter,s.id)">{{s.title}}</a></h2>
            <template v-for="(part,j) in s.parts" :key="j">
              <InlinePython v-if="nativeTorch&&(part.module||part.example?.torch)" :example="part.module||part.example" @resize="schedule"/>
              <div class="prose" v-else-if="part.html" v-html="part.html"></div>
              <InlinePython v-else-if="part.example" :example="part.example" @resize="schedule"/>
              <div class="chapter-actions" v-else-if="part.widget==='actions'">
                <a v-if="taskOf(chapter).length" :href="url(chapter,'ide')" class="btn primary"><Icon name="code"/>进入编程练习<Icon name="arrow" :size="16"/></a>
                <button class="btn" @click="labs"><Icon name="download"/>下载 PyTorch 练习包</button>
              </div>
              <Figure v-else :name="part.widget" :topic="chapter" :caption="part.caption"/>
            </template>
          </section>
          <footer class="end" v-if="!isGuide">
            <p>独立复算、手写并核对后，再记录这一节的学习进度。</p>
            <button class="btn" @click="mark(chapter)"><Icon :name="book.done[chapter]?'check':'pin'"/>{{book.done[chapter]?'已独立完成':'标记为独立完成'}}</button>
            <div class="turn-page">
              <a v-if="previousLesson" class="text-link" :href="url(previousLesson.id)"><Icon name="back"/> {{previousLesson.no}}　{{previousLesson.short}}</a>
              <a class="text-link" :href="url(next.id)">{{next.no==='00'?'返回':next.no}}　{{next.short}} <Icon name="arrow"/></a>
            </div>
          </footer>
          <div v-else class="chapter-actions"><a class="btn primary" :href="url(book.last)">{{book.started?'继续阅读 '+chapters[book.last].no:'从第 1 章开始'}} <Icon name="arrow"/></a></div>
          <footer class="book-imprint">
            <a :href="repo" target="_blank" rel="noopener noreferrer">© 2026 iur33 · GitHub</a>
            <a :href="repo+'/blob/main/LICENSE-DOCS'" target="_blank" rel="noopener noreferrer">图文 CC BY-SA 4.0</a>
            <a :href="repo+'/blob/main/LICENSE'" target="_blank" rel="noopener noreferrer">代码 MIT</a>
            <a :href="repo+'/issues/new?template=reading.yml&amp;title='+encodeURIComponent('['+course.no+'] '+course.short+' · ')" target="_blank" rel="noopener noreferrer">反馈本页</a>
            <a v-if="webDownload" href="./downloads/handbook-offline.html" download="从零学机器学习.html" @click.stop>下载离线 HTML</a>
            <a :href="repo+'/releases/tag/v'+version" target="_blank" rel="noopener noreferrer">首发版 v{{version}}</a>
          </footer>
        </article>
      </main>
      <aside class="outline" aria-label="本节目录">
        <div class="outline-heading"><Icon name="list" :size="17"/>本节目录</div>
        <nav><a v-for="s in course.sections" :key="s.id" :href="url(chapter,s.id)" :class="{current:selected===s.id}">{{s.title}}</a></nav>
        <div class="type-size">
          <button @click="changeSize(-1)" aria-label="减小正文字号" :disabled="book.scale<=.92">A−</button>
          <button @click="book.scale=1" title="恢复默认字号">{{Math.round(book.scale * 100)}}%</button>
          <button @click="changeSize(1)" aria-label="增大正文字号" :disabled="book.scale>=1.2">A+</button>
        </div>
      </aside>
    </div>
  </template>
  <Workspace v-else :topic="chapter" :id="taskId" :key="taskId" @navigate="go"/>
  <component v-if="annotationTool" :is="annotationTool" ref="annotations" :chapter="ide?'':chapter" :blocked="!!modal||ide" @jump="locateNote"/>
  <dialog ref="panel" :class="['pop',modal]" @cancel.prevent="close" @click.self="close" aria-label="手册工具">
    <div class="pop-body" v-if="modal">
      <div class="pop-head">
        <span>{{modal==='search'?'搜索手册':modal==='progress'?'学习进度':'目录'}}</span>
        <button @click="close" class="iconbtn" aria-label="关闭"><Icon name="close"/></button>
      </div>
      <template v-if="modal==='search'">
        <label class="find"><Icon name="search"/><input ref="searchBox" v-model="term" @input="chosen=0" type="search" placeholder="输入知识点、公式名称或代码，例如 梯度" aria-label="搜索关键词"></label>
        <div class="result-list">
          <small>{{term?'找到 '+hits.length+' 项':'快速打开'}}</small>
          <a v-for="(r,i) in hits" :key="r.href" :href="r.href" :class="['result',{chosen:chosen===i}]" @mousemove="chosen=i"><b>{{r.group}}</b><div>{{r.title}}<small>{{term?r.desc:r.meta}}</small></div><Icon name="right" :size="16"/></a>
          <p v-if="!hits.length">没有匹配的内容，试试“掩码”“维度”或“LoRA”。</p>
        </div>
      </template>
      <template v-if="modal==='menu'">
        <div class="mobile-entries"><a href="#guide">学习指南</a><button @click="show('progress')">学习进度</button><button @click="labs">练习包 <Icon name="download" :size="15"/></button></div>
                <div class="mobile-entries small-links"><a href="#notation">符号与维度</a><a href="#setup">运行环境</a><a href="#guide/path">阅读顺序</a></div>
        <div v-if="!ide" class="menu-outline"><small>本节目录</small><a v-for="(s,i) of course.sections" :key="s.id" :href="url(chapter,s.id)" :class="{current:selected===s.id}">{{i+1}}　{{s.title}}</a></div>
        <div class="menu-group" v-for="g in groups" :key="g.no">
          <button @click="showing=showing===g.no?'':g.no" :aria-expanded="showing===g.no">0{{g.no}}　{{g.label}}<Icon :name="showing===g.no?'down':'right'" :size="16"/></button>
          <template v-if="showing===g.no">
            <div v-for="c of g.items" :key="c.id" class="menu-title" :class="{current:chapter===c.id}"><a :href="url(c.id)">{{c.no}}　{{c.short}}</a><a v-if="taskOf(c.id).length" :href="taskPage(c.id)"><Icon name="code" :size="16"/>练习</a></div>
          </template>
        </div>
        <div class="type-size mobile-size"><button @click="changeSize(-1)">A−</button><button @click="book.scale=1">{{Math.round(book.scale*100)}}%</button><button @click="changeSize(1)">A+</button></div>
      </template>
      <template v-if="modal==='progress'">
        <div class="stats"><div><b>{{ids.filter(k=>book.checks[k]).length}} / {{ids.length}}</b>网页题通过</div><div><b>{{topics.filter(t=>book.verified[t.id]).length}} / {{topics.length}}</b>模块自测</div><div><b>{{total}} / {{topics.length}}</b>独立完成</div></div>
        <div class="menu-group" v-for="g in groups" :key="g.no">
          <button @click="showing=showing===g.no?'':g.no" :aria-expanded="showing===g.no">0{{g.no}}　{{g.label}}<small>{{status(g)}} / {{g.items.length}}</small><Icon :name="showing===g.no?'down':'right'" :size="16"/></button>
          <template v-if="showing===g.no">
            <div v-for="c of g.items" :key="c.id" class="progress-topic">
              <a :href="url(c.id)">{{c.no}}　{{c.title}} <Icon name="right" :size="14"/></a>
              <a v-for="t of taskOf(c.id)" :key="t.id" :href="url(c.id,'ide/'+t.id)"><Icon name="code" :size="15"/>{{t.label}}<span>{{book.checks[t.id]?'已通过':'待练习'}}</span></a>
              <a href="#setup/record" class="torch-status"><Icon name="terminal" :size="15"/>PyTorch 模块<span>{{book.verified[c.id]?'自测通过':'未导入'}}</span></a>
              <label><input type="checkbox" v-model="book.done[c.id]">已独立完成本节练习并核对</label>
            </div>
          </template>
        </div>
        <p>网页记录曾通过的题。<a class="text-link" href="#setup/record">模块自测</a>只合并练习包的通过记录，独立完成由你确认。<template v-if="annotationTool">备份包含进度、代码草稿和批注，换设备前请先导出。</template><template v-else>换设备前请先导出备份。</template></p>
        <div class="chapter-actions">
          <button class="btn primary" @click="download(backup(),'学习记录.json','application/json')"><Icon name="download"/>导出备份</button>
          <button class="btn" @click="inputFile.click()"><Icon name="upload"/>导入备份</button>
          <button class="btn" @click="moduleReport.click()"><Icon name="terminal"/>导入模块自测</button>
          <input type="file" accept=".json,application/json" ref="moduleReport" @change="mergeReport" hidden/>
          <input type="file" accept=".json,application/json" ref="inputFile" data-backup @change="importBackup" hidden/>
        </div>
      </template>
      <div v-if="note" class="notice" role="status">{{note}}</div>
    </div>
  </dialog>
  <div v-if="note&&!modal&&!annotations?.open" class="toast" role="status">{{note}}</div>
</div>
</template>

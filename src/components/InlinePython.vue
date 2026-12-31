<script setup>
import {computed,ref,nextTick,onBeforeUnmount} from 'vue'
import {run,explain} from '../run'
import {copyText,download} from '../notebook'
import {nativeTorch,runTorch,notebook} from '../torch'
import Icon from './Icon.vue'

const props=defineProps({example:{type:Object,required:true}})
const emit=defineEmits(['resize'])
const torch=!!(props.example.colab||props.example.module)
const external=torch&&!nativeTorch
const runner=torch?runTorch:run
const code=ref(props.example.code),stdin=ref(props.example.input)
const area=ref(null),editButton=ref(null),consoleBox=ref(null)
const editing=ref(false),wrap=ref(false),busy=ref(false),result=ref(null)
const changed=computed(()=>code.value!==props.example.code||stdin.value!==props.example.input)
const hasInput=computed(()=>props.example.input!==''||/\binput\s*\(/.test(code.value))
const old=computed(()=>result.value&&(result.value.code!==code.value||result.value.input!==stdin.value))
let dispose
function keydown(e){
  if(!e.isComposing&&e.key==='Enter'&&(e.ctrlKey||e.metaKey)){
    e.preventDefault()
    execute()
  }
}
async function toggleEditor(){
  editing.value=!editing.value
  await nextTick()
  if(editing.value)area.value?.focus({preventScroll:true})
  else editButton.value?.focus({preventScroll:true})
  emit('resize')
}
function reset(){
  code.value=props.example.code
  stdin.value=props.example.input
  result.value=null
  editing.value=false
  editButton.value?.focus({preventScroll:true})
  emit('resize')
}
function stop(){
  dispose?.()
  busy.value=false
  result.value={code:code.value,input:stdin.value,state:'已停止',text:'代码已保留，可以修改后再运行。'}
  emit('resize')
}
// Show the line in the learner's code, not the line in the Python harness.
function describe(error){
  const line=[...error.matchAll(/File "<string>", line (\d+)/g)].at(-1)?.[1]
  const reason=error.trimEnd().split('\n').at(-1)
  if(!line||!reason)return explain(error,torch)
  return '第 '+line+' 行 · '+explain(reason,torch)
}
function execute(){
  if(busy.value||external)return
  const program=code.value,input=stdin.value
  result.value=null
  busy.value=true
  function finish(state,text){
    busy.value=false
    result.value={code:program,input,state,text}
    nextTick(()=>{
      const el=consoleBox.value
      if(!el)return
      // Reveal the output when below the fold, leaving the example in view.
      const top=el.getBoundingClientRect().top
      if(top>=0&&top<innerHeight+500&&top+Math.min(el.offsetHeight,132)>innerHeight)
        window.scrollBy(0,top+Math.min(el.offsetHeight,132)-innerHeight+16)
      emit('resize')
    })
  }
  if(!program.trim())return finish('请先输入代码','试试 print(1 + 2)')
  dispose=runner({code:program,inputs:[input],free:true},([r])=>{
    if(r.error)finish('运行出错',[r.log?.trimEnd(),describe(r.error)].filter(Boolean).join('\n'))
    else finish('输出',r.actual||(props.example.module?'定义已加载。点“编辑”，在末尾加上调用和 print()，再一起运行。':'没有打印内容。可以用 print() 显示结果。'))
  },message=>finish('运行出错',explain(message,torch)))
}
onBeforeUnmount(()=>dispose?.())
</script>

<template>
<div class="listing example" :data-runtime="example.module?'module':torch?'torch':'python'" :data-module="example.module" :class="{wrapping:wrap}" @keydown="keydown">
  <div class="code-header">
    <span>{{example.module?example.module+'.py':torch?'PyTorch':'python'}}</span>
    <button type="button" data-wrap :aria-pressed="wrap" @click.stop="wrap=!wrap;emit('resize')">{{wrap?'取消换行':'自动换行'}}</button>
    <button type="button" data-copy aria-label="复制代码" title="复制代码" @click.stop="copyText(code)">复制</button>
    <button type="button" ref="editButton" data-edit :aria-pressed="editing" :disabled="busy" @click="toggleEditor">{{editing?'完成':'编辑'}}</button>
    <a v-if="external" class="colab" :href="example.colab" target="_blank" rel="noopener noreferrer">在 Colab 运行原例<Icon name="arrow" :size="13"/></a>
    <button type="button" v-else-if="busy" data-stop @click="stop"><Icon name="stop" :size="14"/>停止</button>
    <button type="button" v-else data-run title="运行代码 · ⌘ / Ctrl + Enter" @click="execute"><Icon name="play" :size="14"/>{{torch?'运行 PyTorch':'运行'}}</button>
  </div>
  <textarea v-if="editing" ref="area" v-model="code" data-code aria-label="编辑本段 Python 代码" :rows="Math.min(18,Math.max(4,code.split('\n').length))" :wrap="wrap?'soft':'off'" maxlength="99000" spellcheck="false" autocorrect="off" autocapitalize="off" :readonly="busy"></textarea>
  <pre v-else tabindex="0"><code v-if="code===example.code" class="hljs" v-html="example.highlighted"></code><code v-else class="hljs">{{code}}</code></pre>
  <div v-if="editing||changed" class="example-options">
    <span>{{external?'修改保留在当前页':editing?'⌘ / Ctrl + Enter 运行':'本页已修改'}}</span>
    <button type="button" data-reset :disabled="busy" @click="reset"><Icon name="reset" :size="14"/>恢复原例</button>
  </div>
  <div v-if="external" class="example-options local-info">
    <span>{{changed?'Colab 链接只打开原例。要运行改动，请下载后上传到 Colab。':'原例会在新标签页打开。选中代码，按 Shift + Enter。'}}</span>
    <button type="button" data-notebook @click="download(notebook(code),'pytorch.ipynb','application/x-ipynb+json')">下载当前代码 .ipynb</button>
  </div>
  <label v-if="hasInput&&!external" class="example-stdin">输入
    <textarea v-model="stdin" data-stdin aria-label="标准输入，每行对应一次 input()" rows="1" maxlength="32000" placeholder="每行对应一次 input()" spellcheck="false" autocorrect="off" autocapitalize="off" :readonly="busy"></textarea>
  </label>
  <div aria-live="polite" aria-atomic="true">
    <div v-if="busy||result" ref="consoleBox" class="example-result" :class="{failed:result?.state==='运行出错'}">
      <div><span>{{busy?(torch?'正在启动本机 Python…':'正在运行…'):old?'上次输出 · 修改后请重新运行':result.state}}</span>
        <button type="button" v-if="!busy" aria-label="收起输出" title="收起输出" @click="result=null;emit('resize')"><Icon name="close" :size="16"/></button>
      </div>
      <pre v-if="result" data-output tabindex="0">{{result.text}}</pre>
    </div>
  </div>
</div>
</template>

<script setup>
import {index} from '../catalog'
import {computed,ref,onMounted,onUnmounted,watch,nextTick} from 'vue'
import {book,download,labs,copyText,tell,unavailable} from '../notebook'
import {exercises,freeStarter,validate,difference,parameters,ruleText} from '../exercises'
import {run,explain} from '../run'
import Icon from './Icon.vue'
import {nativeTorch,runTorch,notebook} from '../torch'
const props=defineProps({id:String,topic:String})
const emit=defineEmits(['navigate'])
const task=exercises[props.topic].find(t=>t.id===props.id)
const names=parameters(task.starter)
const free=ref(false),area=ref(null),caseIndex=ref(0),busy=ref(false),editTab=ref('input')
const results=ref([]),error=ref(''),selected=ref(0),type=ref(''),source=ref('')
const refs=ref(false),hint=ref(false),editorFailed=ref(false),copied=ref(false)
const current=computed(()=>free.value?'scratch':props.id)
const text=computed({get:()=>book.drafts[current.value]??(free.value?freeStarter:task.starter),set:s=>book.drafts[current.value]=s})
const stringify=v=>JSON.stringify(v)
const input=computed({
  get:()=>book.inputs[current.value]??(free.value?'3 7':stringify(task.cases[0][1])),
  set:s=>book.inputs[current.value]=s
})
const file=computed(()=>free.value?'main.py':task.file)
const visible=computed(()=>results.value[selected.value])
const passed=computed(()=>results.value.filter(r=>r.ok).length)
const headline=computed(()=>{
  if(busy.value)return '运行中…'
  if(error.value)return '运行中断'
  if(!results.value.length)return ''
  const lead=type.value==='ref'?'参考解 · ':type.value==='submit'?'提交 · ':''
  return free.value?(visible.value?.ok?'运行完成':'运行出错'):lead+passed.value+' / '+results.value.length+' 通过'
})
const edited=computed(()=>type.value!=='ref'&&source.value!==text.value&&results.value.length)
let editor,dispose,observer,dead=false

function changeMode(flag){
  if(free.value===flag)return
  stop(false)
  free.value=flag;refs.value=false;hint.value=false;resetConsole()
  if(editor){editor.setValue(text.value);editor.clearHistory();editor.refresh()}
  else if(area.value)area.value.value=text.value
}
function resetConsole(){
  editTab.value='input';results.value=[];error.value='';selected.value=0
}
function reset(){
  if(busy.value)return
  if(!confirm('恢复初始代码与输入？此题的当前草稿将被替换。'))return
  delete book.drafts[current.value];delete book.inputs[current.value]
  if(editor){editor.setValue(text.value);editor.clearHistory()}
  else area.value.value=text.value
  caseIndex.value=0;resetConsole()
}
function stop(show=true){
  if(!busy.value)return
  dispose?.();busy.value=false
  if(show){results.value=[];error.value='已停止运行。代码和输入都保留在编辑器中。';editTab.value='output'}
}
function execute(kind='run'){
  if(busy.value)return
  const fixed=!free.value&&kind!=='run'
  resetConsole()
  editTab.value='output';type.value=kind
  let inputs
  try{
    if(input.value.length>32000&&!fixed)throw Error('输入过长，请缩短至 32000 个字符内。')
    if(free.value)inputs=[input.value]
    else if(fixed)inputs=task.cases.map(c=>c[1])
    else{
      let args
      try{args=JSON.parse(input.value)}
      catch{throw Error('输入需要合法 JSON。请用英文方括号、逗号和小写的 true 或 false。')}
      const problem=validate(props.id,args)
      if(problem)throw Error(problem)
      inputs=[args]
    }
  }catch(e){error.value=e.message;return}
  source.value=text.value
  const code=kind==='ref'?task.ref:source.value
  if(!code.trim()){error.value='请先输入 Python 代码。';return}
  busy.value=true
  const runner=free.value&&nativeTorch?runTorch:run
  dispose=runner({code,inputs,free:free.value,ref:!free.value&&!fixed?task.ref:null},res=>{
    busy.value=false
    results.value=res.map((r,i)=>{
      const expected=fixed?task.cases[i][2]:r.expected
      const msg=r.error?explain(r.error,runner===runTorch):free.value?'':difference(r.actual,expected,props.id)
      return {ok:!msg,msg,expected,actual:r.actual,log:r.log,args:inputs[i],label:fixed?task.cases[i][0]:'当前输入',hint:fixed?task.cases[i][3]:''}
    })
    selected.value=Math.max(0,results.value.findIndex(t=>!t.ok))
    if(kind==='submit'&&!free.value&&results.value.every(t=>t.ok)){
      book.checks[props.id]=true
      tell('本题全部样例通过，已记录。')
    }
  },msg=>{busy.value=false;error.value=explain(msg,runner===runTorch)})
}
function handleKey(e){
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!e.defaultPrevented){e.preventDefault();execute()}
}
function loadCase(i){
  if(busy.value)return
  caseIndex.value=i
  input.value=stringify(task.cases[i][1])
  editTab.value='input'
}
function newTry(){
  input.value=JSON.stringify(visible.value.args);editTab.value='input';nextTick(()=>editor?.focus())
}
function switchTask(e){emit('navigate','#'+e.target.value)}
async function copyRef(){
  await copyText(task.ref)
  copied.value=true
  setTimeout(()=>copied.value=false,2500)
}
onMounted(async()=>{
  area.value.value=text.value
  try{
    const {mountEditor}=await import('../editor')
    if(dead)return
    editor=mountEditor(area.value,s=>text.value=s,()=>execute())
    observer=new ResizeObserver(()=>editor?.refresh())
    observer.observe(area.value.parentElement)
    await nextTick();editor.refresh()
  }catch{editorFailed.value=true}
})
watch(busy,v=>editor?.setOption('readOnly',v))
onUnmounted(()=>{dead=true;dispose?.();observer?.disconnect();editor?.toTextArea()})
</script>

<template>
<main class="work" @keydown="handleKey">
  <div class="work-top">
    <a :href="'#'+topic+'/practice'" class="return"><Icon name="back"/>返回讲解</a>
    <select aria-label="选择练习" :value="topic+'/ide/'+id" @change="switchTask" :disabled="busy">
      <optgroup v-for="(set,k) in exercises" :key="k" :label="index[k].no+' '+index[k].short">
        <option v-for="t in set" :key="t.id" :value="k+'/ide/'+t.id">{{book.checks[t.id]?'✓ ':''}}{{index[k].no}} · {{t.label}}</option>
      </optgroup>
    </select>
    <div class="switcher"><button :aria-pressed="!free" @click="changeMode(false)">手写判题</button><button :aria-pressed="free" @click="changeMode(true)">自由运行</button></div>
  </div>
  <div class="work-layout">
    <aside class="spec">
      <div class="spec-inner" v-if="!free">
        <div class="kicker">{{index[topic].no+'　'+index[topic].short}} <span v-if="book.checks[id]"><Icon name="check" :size="15"/>曾通过</span></div>
        <h1>{{task.label}}</h1>
        <p>{{task.goal}}</p>
        <h2>输入参数</h2>
        <ul><li v-for="item of task.inputs" :key="item">{{item}}</li></ul>
        <h2>返回值</h2><p>{{task.output}} 请在 <code>solve</code> 里用 <code>return</code> 返回题目要求的结果。</p>
        <h2>样例 <small>共 {{task.cases.length}} 组</small></h2>
        <select class="select-case" aria-label="选择样例" v-model.number="caseIndex">
          <option v-for="(item,i) of task.cases" :key="i" :value="i">{{i+1}}　{{item[0]}}</option>
        </select>
        <div class="sample">
          <small>输入</small><pre>{{stringify(task.cases[caseIndex][1])}}</pre>
          <small>预期输出</small><pre>{{stringify(task.cases[caseIndex][2])}}</pre>
          <button class="mini" @click="loadCase(caseIndex)" :disabled="busy">载入当前输入 <Icon name="arrow" :size="14"/></button>
        </div>
        <p class="aside-note">输出形状必须一致。{{ruleText(id)}}</p>
        <button class="detail-title" @click="hint=!hint" :aria-expanded="hint"><Icon name="light"/>解题提示<Icon name="down"/></button>
        <ol v-if="hint"><li v-for="h of task.hints" :key="h">{{h}}</li></ol>
        <button class="detail-title" @click="refs=!refs" :aria-expanded="refs"><Icon name="eye"/>查看参考实现<Icon name="down"/></button>
        <div v-if="refs" class="ref-code">
          <p>试跑只检查参考代码，不清空草稿，也不计入自己的进度。</p>
          <pre>{{task.ref}}</pre>
          <div><button class="mini" :disabled="busy" @click="execute('ref')"><Icon name="play" :size="14"/>试跑参考解</button><button class="mini" @click="copyRef">{{copied?'已请求复制':'复制参考解'}}</button></div>
        </div>
        <a v-for="(t,i) of exercises[topic]" :key="t.id" v-show="t.id!==id" class="related" :href="'#'+topic+'/ide/'+t.id">另一题 · {{t.label}} <Icon name="arrow"/></a>
        <button class="text-link" @click="labs"><Icon name="download" :size="16"/>下载完整 PyTorch 练习包</button>
      </div>
      <div v-else class="spec-inner">
        <div class="kicker">{{nativeTorch?'PYTHON · PYTORCH':'MICROPYTHON'}}</div><h1>自由输入与输出</h1>
        <p>写一小段 Python，试算一个矩阵或打印中间值。用 <code>input()</code> 按行读取输入框，用 <code>print()</code> 输出结果。</p>
        <h2>试一次两数相加</h2><div class="sample"><small>代码</small><pre>{{freeStarter}}</pre><small>输入</small><pre>3 7</pre><small>输出</small><pre>10.0</pre></div>
        <p v-if="nativeTorch">每次运行都会启动新的本机 Python。可以直接写 <code>import torch</code>。代码拥有本机文件和网络访问权限，只运行你信任的内容。自由运行不计入判题进度。</p>
        <template v-else>
          <p>浏览器支持列表、基本语法和 <code>math</code>。要运行 PyTorch，可以把当前代码下载为笔记本，在 <a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer">Colab</a> 里上传。自由运行不计入判题进度。</p>
          <button class="text-link" @click="download(notebook(text),'scratch.ipynb','application/x-ipynb+json')"><Icon name="download" :size="16"/>下载当前代码 .ipynb</button>
        </template>
        <button class="text-link" @click="changeMode(false)"><Icon name="back" :size="16"/>回到题目</button>
      </div>
    </aside>
    <div class="workspace">
      <div class="editor-top"><span><Icon name="code" :size="17"/>{{file}}</span>
        <small>{{unavailable?'草稿仅保留在本页':editorFailed?'纯文本编辑':'草稿自动保存'}}</small>
        <button title="保存代码到文件" aria-label="保存代码到文件" class="iconbtn" @click="download(text,file)"><Icon name="download" :size="17"/></button>
        <button title="重置代码" aria-label="重置代码" class="iconbtn" @click="reset" :disabled="busy"><Icon name="reset" :size="17"/></button>
      </div>
      <div class="code-area"><textarea ref="area" aria-label="输入 Python 代码" spellcheck="false" @input="text=$event.target.value" :readonly="busy" maxlength="99000"></textarea></div>
      <div class="control-line">
        <small><i></i>{{free&&nativeTorch?'PyTorch · 本机 Python':'MicroPython · 本地运行'}}</small>
        <button v-if="busy" class="btn stop" @click="stop()"><Icon name="stop" :size="16"/>停止</button>
        <template v-else>
          <button :class="['btn', {primary:free}]" @click="execute()" title="Ctrl / ⌘ + Enter"><Icon name="play" :size="15"/>运行</button>
          <button v-if="!free" class="btn primary" @click="execute('submit')"><Icon name="check" :size="16"/>提交判题</button>
        </template>
      </div>
      <div class="console-tabs">
        <button :class="{on:editTab==='input'}" @click="editTab='input'">{{free?'标准输入':'自定义输入'}}</button>
        <button :class="{on:editTab==='output'}" @click="editTab='output'">运行结果</button>
        <span role="status" :class="{bad:error||passed!==results.length}">{{headline}}</span>
      </div>
      <div class="console-body">
        <div class="input-side" v-show="editTab==='input'">
          <p v-if="free">每次 input() 会读取一行。程序结束后查看标准输出。</p>
          <p v-else>用 JSON 数组传入 {{names.length}} 个参数，依次为 <code>{{names.join('、')}}</code>。“运行”检查下方输入，“提交判题”检查全部样例。</p>
          <textarea v-model="input" aria-label="测试输入" maxlength="32000" :readonly="busy" spellcheck="false"></textarea>
        </div>
        <div v-if="editTab==='output'" class="output-side">
          <p v-if="busy">正在运行…</p>
          <pre v-else-if="error" class="error">{{error}}</pre>
          <p v-else-if="!visible">点击运行，结果和调试信息会显示在这里。</p>
          <template v-else>
            <p v-if="edited" class="changed">代码已经更新，以下是上一次运行的结果。</p>
            <div v-if="!free" class="case-tabs">
              <button v-for="(r,i) in results" :key="i" :class="{bad:!r.ok}" :aria-pressed="selected===i" @click="selected=i">
                <Icon :name="r.ok?'check':'close'" :size="14"/>{{r.label}}
              </button>
            </div>
            <div class="verdict" v-if="visible.msg"><pre>{{visible.msg}}</pre><span>{{visible.hint}}</span></div>
            <template v-if="free"><small>标准输出</small><pre>{{visible.actual||visible.log||'（无输出）'}}</pre></template>
            <template v-else>
              <div class="pair"><div><small>实际返回</small><pre>{{visible.actual===undefined?'（无返回值）':stringify(visible.actual)}}</pre></div><div><small>预期返回</small><pre>{{stringify(visible.expected)}}</pre></div></div>
              <div v-if="visible.log"><small>打印输出</small><pre>{{visible.log}}</pre></div>
              <small>输入</small><pre>{{stringify(visible.args)}}</pre>
              <button class="mini" @click="newTry">用这组输入调试 <Icon name="arrow" :size="14"/></button>
            </template>
          </template>
        </div>
      </div>
    </div>
  </div>
</main>
</template>

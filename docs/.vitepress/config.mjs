import {defineConfig} from 'vitepress'
import {mark} from '../../src/mark.js'
import {prepare} from '../../scripts/prepare.mjs'

// Static chapter HTML can paint while the Vue bundle is still in flight.
// Hold only the requested lab download. A second click cannot duplicate it,
// and clicking elsewhere or changing the route cancels the pending action.
function deferLabDownload(){
  let pending
  function capture(event){
    if(!event.isTrusted)return
    const target=event.target.closest?.('.tools button,.chapter-actions button,.mobile-entries button:last-child')
    pending=null
    if(!target||target.disabled)return
    event.preventDefault()
    event.stopImmediatePropagation()
    pending={target,url:location.href}
  }
  document.addEventListener('click',capture,true)
  document.addEventListener('handbook-ready',()=>{
    document.removeEventListener('click',capture,true)
    if(pending?.target.isConnected&&pending.url===location.href)pending.target.click()
  },{once:true})
}

export default defineConfig({
  title:'从零学机器学习',
  lang:'zh-CN',
  head:[
    ['link',{rel:'icon',type:'image/svg+xml',href:mark}],
    ['script',{},'('+deferLabDownload.toString()+')()']
  ],
  description:'机器学习、深度学习与强化学习。跟着例子推导公式，手写 PyTorch 模块，用网页练习检查结果。',
  base:process.env.HANDBOOK_BASE || '/',
  srcDir:'.generated/pages',
  outDir:'../dist/site',
  appearance:false,
  lastUpdated:false,
  vite:{
    server:{fs:{allow:['..', process.cwd()]}},
    plugins:[{
      name:'watch-handbook',
      handleHotUpdate(ctx){
        if(/\/(docs\/(chapters|guide)\/.*\.md|docs\/checks\/[^/]+\.json|labs\/solutions\/.*\.py|src\/python-worker\.js)$/.test(ctx.file)){
          prepare()
          ctx.server.ws.send({type:'full-reload'})
        }
      }
    }]
  }
})

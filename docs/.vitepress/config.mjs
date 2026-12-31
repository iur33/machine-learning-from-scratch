import {defineConfig} from 'vitepress'
import {mark} from '../../src/mark.js'
import {prepare} from '../../scripts/prepare.mjs'

export default defineConfig({
  title:'深度学习与大模型后训练',
  lang:'zh-CN',
  head:[['link',{rel:'icon',type:'image/svg+xml',href:mark}]],
  description:'从零手写深度学习与大模型后训练',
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

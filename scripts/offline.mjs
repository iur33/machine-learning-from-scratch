import {mark} from '../src/mark.js'
import {build} from 'vite'
import {zipSync,strToU8} from 'fflate'
import vue from '@vitejs/plugin-vue'
import fs from 'node:fs'
import assert from 'node:assert/strict'

const result=await build({
  configFile:false, plugins:[vue()], mode:'production',
  // Preserve identifiers so concurrent transforms cannot change the offline file's bytes.
  esbuild:{minifyIdentifiers:false,minifySyntax:true,minifyWhitespace:true},
  define:{'process.env.NODE_ENV':'"production"',__VUE_OPTIONS_API__:false,__VUE_PROD_DEVTOOLS__:false},
  build:{
    // The editor and its add-ons import the same CommonJS entry. When
    // inferred automatically, its wrapper depends on plugin traversal order.
    commonjsOptions:{strictRequires:'**/codemirror/lib/codemirror.js'},
    target:'es2020',cssCodeSplit:false,assetsInlineLimit:1e7,write:false,
    lib:{entry:'src/main.js',name:'Handbook',formats:['iife']},
    rollupOptions:{output:{inlineDynamicImports:true}}
  }
})
const {output}=Array.isArray(result)?result[0]:result
const js=output.find(x=>x.type==='chunk').code.replace(/<\/script/gi,'<\\/script')
const css=output.filter(x=>x.fileName.endsWith('.css')).map(x=>x.source).join('\n')
assert(css.includes('data:font/woff2;base64,'))
assert(!/<\/style/i.test(css))
assert(!/url\((?!["']?data:)/.test(css))
const notices=['vendor/python/LICENSE','node_modules/katex/LICENSE','node_modules/codemirror/LICENSE',
  'node_modules/vue/LICENSE','node_modules/vitepress/LICENSE','node_modules/fflate/LICENSE','node_modules/highlight.js/LICENSE','node_modules/markdown-it/LICENSE']
const credits=notices.map(x=>(x==='vendor/python/LICENSE'?'MicroPython':x.split('/').slice(-2)[0])+'\n'+fs.readFileSync(x,'utf8')).join('\n\n')
const licenses=['LICENSE','LICENSE-DOCS','COPYING.md'].map(p=>p+'\n'+fs.readFileSync(p,'utf8')).join('\n\n')
assert(!/<\/script/i.test(credits+licenses))
if(fs.existsSync('dist/site/index.html')){
  fs.writeFileSync('dist/site/THIRD-PARTY.txt',credits)
  for(const name of ['LICENSE','LICENSE-DOCS'])fs.copyFileSync(name,'dist/site/'+name+'.txt')
}
const page=`<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval' 'unsafe-eval' blob:; style-src 'unsafe-inline'; font-src data:; img-src data: blob:; connect-src 'none'; worker-src blob:; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<link rel="icon" type="image/svg+xml" href="${mark}">
<title>从零学机器学习</title>
<style>${css}</style></head><body><div id="app"></div>
<noscript>请在浏览器中启用 JavaScript 阅读离线手册。</noscript>
<script>${js}</script>
<script type="text/plain" id="licenses">${licenses}</script>
<script type="text/plain" id="third-party">${credits}</script>
</body></html>`
const book='从零学机器学习.html'
fs.writeFileSync('dist/'+book,page)
// Keep existing file:// bookmarks on upgrades. New installs need only one HTML.
const previous='dist/深度学习与大模型后训练.html'
if(fs.existsSync(previous)&&fs.lstatSync(previous).isFile())fs.writeFileSync(previous,page)
if(fs.existsSync('dist/site/index.html')){
  const dest='dist/site/downloads/'
  fs.mkdirSync(dest,{recursive:true})
  fs.writeFileSync(dest+'handbook-offline.html',page)
  // A ZIP downloads even when reached through a cross-origin README link.
  const archive=zipSync({[book]:strToU8(page)},{level:6,mtime:new Date(2026,11,31)})
  fs.writeFileSync(dest+'handbook-offline.zip',archive)
  fs.copyFileSync('dist/pytorch-labs.zip',dest+'pytorch-labs.zip')
}
console.log('Offline size:',Buffer.byteLength(page),'bytes')

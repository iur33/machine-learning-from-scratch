/** Build a human-readable directory without copying or downloading third-party materials. */
import {readFileSync,writeFileSync} from 'node:fs'
import {readChapter} from './chapters.mjs'
import {catalog,index} from '../src/catalog.js'
import assert from 'node:assert/strict'
let out='# 资料来源与使用范围\n\n每一节列出所用的公式、算法、实现约定或实验依据。题目、数值例子和教学图由本书另行设计。外部文献需联网查看。网页手册的「学习指南 → 每一节参考了什么」提供相同的分节索引。\n\nPyTorch API 链接采用稳定版入口，2026 年 12 月 31 日核对时指向 2.16。该入口会更新。练习实际测试的版本为 2.5.1 和 2.14.1。复现实验请看各项目中记录的版本。\n'
let group=''
for(const c of catalog){
  if(group!==c.group){
    group=c.group
    out+='\n## 第 '+c.no[0]+' 章　'+group+'\n'
  }
  const body=readChapter(c.file).split(/^## .* \{#sources\}\s*$/m)
  assert.equal(body.length,2,c.file)
  const notes=body[1].trim().replace(/\]\(#([\w-]+)(?:\/[\w/-]+)?\)/g,(_,id)=>']('+index[id].file+')')
  out+='\n### ['+c.no+'　'+c.short+']('+c.file+')\n\n'+notes+'\n'
}
if(process.argv.includes('--check'))assert.equal(readFileSync('SOURCES.md','utf8'),out,'运行 pnpm run sources 更新索引')
else writeFileSync('SOURCES.md',out)
console.log('Reference directory:',catalog.length,'sections.')

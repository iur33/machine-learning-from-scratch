// Run via checks/renderer.swift against a private, non-persistent WebKit view.
// Uses the public controls. Nothing is sent over the network.
const send=msg=>window.webkit.messageHandlers.result.postMessage(msg)
const assert=(value,msg)=>{if(!value)throw Error(msg)}
const find=s=>document.querySelector(s)
const all=s=>Array.from(document.querySelectorAll(s))
function waitFor(test,why){
  if(test())return Promise.resolve()
  return new Promise((ok,fail)=>{
    const observer=new MutationObserver(()=>{
      if(test()){observer.disconnect();clearTimeout(timer);ok()}
    })
    const timer=setTimeout(()=>{observer.disconnect();fail(Error(why))},9500)
    observer.observe(document.documentElement,{attributes:true,subtree:true,childList:true,characterData:true})
  })
}
async function route(key,selector){
  location.hash=key
  await waitFor(()=>find(selector),'找不到 '+selector)
  void document.body.offsetHeight
  await document.fonts.ready
}
async function run(){
  let formulas=0, blocks=0, overflow=0
  await waitFor(()=>find('.group-heading'),'目录未载入')
  const pages=[['guide','path'],['notation','letters'],['setup','browser']]
  for(const button of all('.group-heading')){
    if(button.getAttribute('aria-expanded')==='false')button.click()
    await waitFor(()=>button.parentElement.querySelector('.lesson-link'),'未能展开目录')
    for(const link of button.parentElement.querySelectorAll('.lesson-link')){
      pages.push([link.getAttribute('href').slice(1),'sources'])
    }
  }
  assert(new Set(pages.map(x=>x[0])).size===51,'课程目录缺项')
  for(const [name,section] of pages){
    await route(name,'#'+name+'-'+section)
    const count=all('.equation').length
    blocks+=count
    if(section==='sources'){
      assert(count>0&&find('.self-check')&&find('.listing')&&find('.lesson-figure'),name+' 缺少教学单元')
      assert(find('.lesson-link.on')?.getAttribute('href')==='#'+name,'章节高亮未跟随 '+name)
    }
    assert(!find('.katex-error'),'未解析的公式')
    formulas+=all('.katex').length
    for(const f of all('.formula')){
      assert(f.firstElementChild.clientHeight>0,'空白公式')
      if(f.scrollWidth-f.clientWidth>2)overflow++
    }
    assert(document.documentElement.scrollWidth-innerWidth<3,name+' 整页溢出')
    assert(find('#reading').clientWidth>=Math.min(280,targetWidth*.85),'正文过窄')
  }
  if(overflow)throw Error(overflow+' 个显示公式超宽')
  if(targetWidth===1280){
    find('.lookup').click()
    await waitFor(()=>find('.find input'),'未打开搜索')
    const query=find('.find input')
    query.value='Self Attention'
    query.dispatchEvent(new Event('input',{bubbles:true}))
    await waitFor(()=>find('.result')?.getAttribute('href')==='#attention','搜索结果不匹配')
    find('.result').click()
    await waitFor(()=>find('.river'),'搜索无法进入正文')
    find('button[aria-label="选取查询 钻进"]').click()
    all('button').find(b=>b.textContent.trim()==='因果').click()
    await waitFor(()=>all('.token-grid button.blocked').length===2,'掩码图状态错误')
    find('.tex summary').click()
    await waitFor(()=>find('.tex[open] code')?.textContent.length>8,'未显示 LaTeX 源码')
    for(const [name,n] of [['attention',6],['lora',5]]){
      await route(name+'/ide','.CodeMirror')
      await waitFor(()=>find('.spec-inner h1')&&find('.editor-top span')?.innerText.includes(name),'题目切换失败')
      all('.detail-title').at(-1).click()
      await waitFor(()=>find('.ref-code pre'),'参考解未显示')
      if(!find('.ref-code')||!find('.ref-code pre'))throw Error('参考解不存在')
      find('.ref-code button').click()
      await waitFor(()=>find('.console-tabs [role=status]').innerText.includes(n+' / '+n+' 通过'),'判题未通过 '+find('.console-body').innerText.slice(-120))
      if(name==='lora'){
        find('.switcher button:last-child').click()
        await waitFor(()=>find('.editor-top span')?.innerText.includes('main.py'),'未打开自由运行')
        const cm=find('.CodeMirror').CodeMirror
        const input=find('.input-side textarea')
        input.value='计算\n5 6'
        input.dispatchEvent(new Event('input',{bubbles:true}))
        cm.setValue('print(input(), end="!")\nprint(sum(map(int,input().split())))')
        find('.control-line button.btn').click()
        await waitFor(()=>find('.output-side pre')?.innerText==='计算!11','中文输入输出失败')
        cm.setValue('while True:\n    pass')
        find('.control-line button.btn').click()
        await waitFor(()=>find('.btn.stop'),'未出现停止按钮')
        find('.btn.stop').click()
        await waitFor(()=>find('.output-side pre')?.innerText.includes('已停止'),'未停止程序')
        cm.setValue('print(37)')
      }
      await route('guide','#guide-path')
    }
  }
  if(targetWidth===1280){
    await route('lora/ide','.CodeMirror')
    find('.switcher button:last-child').click()
    await waitFor(()=>find('.CodeMirror')?.CodeMirror?.getValue()==='print(37)','草稿没有恢复')
    await route('guide','#guide-path')
  }
  assert(performance.getEntriesByType('resource').every(r=>!/^https?:/i.test(r.name)),'unexpected network')
  return 'OK '+innerWidth+' px · '+pages.length+' pages · '+blocks+' equations · '+formulas+' math spans · '+overflow+' overflow'+(targetWidth===1280?' · judges, search, diagram, TeX, I/O, stop, draft OK':'')
}
run().then(send,e=>send('ERROR '+targetWidth+' '+e.message))

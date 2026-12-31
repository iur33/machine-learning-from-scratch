import {existsSync,readFileSync} from 'node:fs'
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
function image(bytes,alt,mode){
  return '<img class="'+mode+'" src="data:image/png;base64,'+bytes.toString('base64')+'" alt="'+escape(alt)+'">'
}
function panel(t,kind,label){
  const path='docs/images/'+kind+'/'+t.key+'.png'
  const original=existsSync(path)?readFileSync(path):t[kind]
  return '<figure><figcaption>'+label+'</figcaption>'+image(t[kind],t.label,'fresh')+image(original,t.label,'previous')+'</figure>'
}
export function preview(items){
  const sections=items.map(t=>`
    <section id="${t.key}">
      <h2><small>图 ${t.no}</small>${escape(t.label)}</h2>
      <p>${escape(t.caption)}</p>
      <div class="pair">${panel(t,'figures','桌面版')}${panel(t,'compact','手机版')}</div>
    </section>`)
  return `<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>图示预览 · 从零学机器学习</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f7f9fa;color:#162338;font:15px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
header{position:sticky;top:0;z-index:1;background:#fff;border-bottom:1px solid #dbe6ec}
nav,main{width:min(1150px,94%);margin:auto}
nav,fieldset{display:flex;align-items:center;gap:6px}
nav{justify-content:space-between;padding:12px 0;flex-wrap:wrap}
h1{font-size:17px;margin:0}
fieldset{padding:3px;margin:0;border-radius:10px;background:#eff3f5;border:0}
label{cursor:pointer;font-size:14px;padding:3px 12px;color:#506273;border-radius:7px}
input{position:absolute;opacity:0}
label:has(:checked){color:#007863;background:white;box-shadow:0 1px 4px #27324919;font-weight:600}
label:focus-within{outline:2px solid #007863}
.previous,body:has(#old:checked) .fresh{display:none}
body:has(#old:checked) .previous{display:block}
section{padding:27px 0 36px;border-bottom:1px solid #dbe6ec;scroll-margin-top:80px}
h2{font-size:22px;margin:0}
small{color:#007863;font-size:15px;display:inline-block;margin-right:16px}
p{margin:8px 0 18px;max-width:52em;color:#425774}
.pair{display:grid;grid-template-columns:minmax(0,752px) 324px;gap:32px;align-items:start}
figure{margin:0;min-width:0}
figcaption{color:#526781;font-size:13px;margin-bottom:7px}
img{width:100%;height:auto;display:block;background:#fff;border-radius:13px}
@media(max-width:890px){.pair{grid-template-columns:1fr}figure:last-child{width:min(100%,324px);grid-row:1}}
</style></head><body>
<header><nav><h1>从零学机器学习　·　图示预览</h1><fieldset aria-label="对照版本">
<label><input name="compare" type="radio" checked>本次预览</label>
<label><input name="compare" type="radio" id="old">原图</label>
</fieldset></nav></header>
<main>${sections.join('')}</main></body></html>`
}

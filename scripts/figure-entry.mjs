/** Minimal reader with the same diagram selector, grid and styles as the book. */
import {createApp,h} from 'vue'
import Figure from '../src/components/Figure.vue'
import '../src/styles/index.css'

let app
window.showExample=({name,topic,intro})=>{
  app?.unmount()
  const node=document.querySelector('article>div')
  node.className=intro?'intro':'chapter-block'
  app=createApp({render:()=>h(Figure,{name,topic})})
  app.mount(node)
}

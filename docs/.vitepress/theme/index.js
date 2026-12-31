import {h,onMounted} from 'vue'
import {useData} from 'vitepress'
import Book from '../../../src/Book.vue'
import '../../../src/styles/index.css'

export default {
  Layout:{
    setup(){
      const {frontmatter}=useData()
      onMounted(()=>document.dispatchEvent(new Event('handbook-ready')))
      return ()=>h(Book,{initial:frontmatter.value.lesson||'guide'})
    }
  }
}

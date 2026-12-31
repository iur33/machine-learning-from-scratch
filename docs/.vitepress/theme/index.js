import {h} from 'vue'
import {useData} from 'vitepress'
import Book from '../../../src/Book.vue'
import '../../../src/styles/index.css'

export default {
  Layout:{
    setup(){
      const {frontmatter}=useData()
      return ()=>h(Book,{initial:frontmatter.value.lesson||'guide'})
    }
  }
}

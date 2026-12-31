import {createApp} from 'vue'
import Book from './Book.vue'
import {book} from './notebook'
import Annotations from './components/Annotations.vue'
import './styles/index.css'
import './styles/annotations.css'

// The Mac bundle and a double-clicked HTML use this file entry. Even the
// downloadable copy stays in web mode while viewed directly over HTTPS.
const local=location.protocol==='file:'
if(local)book.annotations=[]
createApp(Book,local?{annotationTool:Annotations}:{}).mount('#app')

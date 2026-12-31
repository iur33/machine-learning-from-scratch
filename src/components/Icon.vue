<script setup>
defineProps({name:String,size:{type:Number,default:18}})
const strokes={
  book:'M12 6C9 4 6 3 2 4v15q5-1 10 2 5-3 10-2V4q-5-1-10 2v15',
  code:'m7 7-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  progress:'M4 20V10M10 20V4M16 20v-7M22 20H2',
  moon:'M20.9 13.5A9 9 0 0 1 10.5 3.1a9 9 0 1 0 10.4 10.4Z',
  sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M19 5l-1.5 1.5M5 19l1.5-1.5M19 19l-1.5-1.5 M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0',
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5',
  down:'m6 9 6 6 6-6',right:'m9 5 7 7-7 7',arrow:'M4 12h16m-6-6 6 6-6 6',
  back:'M20 12H4m6-6-6 6 6 6',collapse:'M5 8l4-4 4 4M5 16l4 4 4-4',
  menu:'M3 6h18M3 12h18M3 18h18',close:'m5 5 14 14M5 19 19 5',
  download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  layers:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  list:'M8 6h13M8 12h13M8 18h13M3 6h.2M3 12h.2M3 18h.2',
  notes:'M6 3h12a2 2 0 0 1 2 2v16H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm-2 16a2 2 0 0 1 2-2h14M8 8h8M8 12h5',
  check:'M4 12l5 5L20 6',clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
  external:'M7 17 18 6M8 6h10v10',play:'m6 4 14 8-14 8z',stop:'M5 5h14v14H5z',
  reset:'M3 11a9 9 0 1 1 2.5 7M3 4v7h7',
  light:'M9 18h6m-5 3h4M8 15c0-2-3-2.8-3-6a7 7 0 0 1 14 0c0 3.2-3 4-3 6z',
  compass:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M16 8l-3 5-5 3 3-5z',
  terminal:'m4 6 6 6-6 6 M12 18h8',
  eye:'M2 12q10-16 20 0-10 16-20 0z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  sliders:'M3 7h7m4 0h7M3 17h4m4 0h10 M14 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M11 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  link:'M9 15l6-6M11 6l2-2a5 5 0 0 1 7 7l-2 2M13 18l-2 2a5 5 0 0 1-7-7l2-2',
  matrix:'M7 3H3v18h4M17 3h4v18h-4M9 9h.1M15 9h.1M9 15h.1M15 15h.1',
  upload:'M12 16V3M7 8l5-5 5 5M4 16v5h16v-5',
  cursor:'M4 3l15 8-6 2-2 7zM14 14l6 6',edit:'m4 16 12-12 4 4-12 12-5 1z M14 6l4 4',
  plus:'M12 5v14M5 12h14',minus:'M5 12h14',pin:'m6 3 12 0v18l-6-4-6 4z'
}
</script>
<template>
  <svg v-if="name==='brand'" :width="size" :height="size" viewBox="0 0 38 38" aria-hidden="true" fill="none">
    <path d="M2 8q9-1 16 4v21Q11 28 2 29Z" fill="#0e957c"/>
    <path d="M20 12q7-5 16-4v21q-9-1-16 4Z" fill="#086f60"/>
    <path d="M20 12 31 4v19L20 30Z" fill="#54cbaa"/>
    <path d="M6 14q5 0 9 2M6 19q5 0 9 2" stroke="white" stroke-width="1.6" opacity=".85" stroke-linecap="round"/>
  </svg>
  <svg v-else :width="size" :height="size" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path :d="strokes[name]"/></svg>
</template>

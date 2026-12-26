import { createRouter, createWebHistory } from 'vue-router'

import HistoryPage from './pages/HistoryPage.vue'
import NewAnalysisPage from './pages/NewAnalysisPage.vue'

export const routes = [
  { path: '/', name: 'new', component: NewAnalysisPage, meta: { title: 'New analysis' } },
  { path: '/history', name: 'history', component: HistoryPage, meta: { title: 'History' } },
  { path: '/:rest(.*)*', redirect: '/' },
]

export const router = createRouter({ history: createWebHistory(), routes })

router.afterEach((to) => {
  document.title = to.meta.title ? `${to.meta.title} | OrthoAI` : 'OrthoAI'
})

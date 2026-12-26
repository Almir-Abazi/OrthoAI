import { createRouter, createWebHistory } from 'vue-router'

import HistoryPage from './pages/HistoryPage.vue'
import IntroPage from './pages/IntroPage.vue'
import NewAnalysisPage from './pages/NewAnalysisPage.vue'

export const routes = [
  {
    path: '/',
    name: 'intro',
    component: IntroPage,
    meta: { bare: true },
    beforeEnter: (to) => (to.query.analysis ? { name: 'new', query: to.query } : true),
  },
  { path: '/analyze', name: 'new', component: NewAnalysisPage, meta: { title: 'New analysis' } },
  { path: '/history', name: 'history', component: HistoryPage, meta: { title: 'History' } },
  { path: '/:rest(.*)*', redirect: '/' },
]

export const router = createRouter({
  history: createWebHistory(),
  routes,
  scrollBehavior: (to, from, saved) => saved ?? { top: 0 },
})

router.afterEach((to) => {
  document.title = to.meta.title ? `${to.meta.title} | OrthoAI` : 'OrthoAI'
})

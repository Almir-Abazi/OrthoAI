import { createApp } from 'vue'

import App from './App.vue'
import { router } from './router.js'
import './styles/index.css'

const app = createApp(App).use(router)
router.isReady().finally(() => app.mount('#app'))

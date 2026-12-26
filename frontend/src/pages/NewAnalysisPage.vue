<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { analyze, getAnalysis, getHealth, uploadImage } from '../api.js'
import AnalysisViewer from '../components/AnalysisViewer.vue'
import FeedbackPanel from '../components/FeedbackPanel.vue'
import ReportPanel from '../components/ReportPanel.vue'
import ResultPanel from '../components/ResultPanel.vue'
import UploadZone from '../components/UploadZone.vue'
import XrayFrame from '../components/XrayFrame.vue'
import { isDicom } from '../format.js'

const route = useRoute()
const router = useRouter()

const file = ref(null)
const previewUrl = ref(null)
const unreadable = ref(false)
const dicom = ref(false)
const uploaded = ref(null)
const busy = ref(false)
const error = ref('')
const result = ref(null)
const duplicate = ref(false)
const loadError = ref('')
const serviceProblem = ref('')
const resultHeading = ref(null)
const viewer = ref(null)
const report = ref(null)

let run = 0

const analysisId = computed(() => route.query.analysis ?? null)

function clearFile() {
  run += 1
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  file.value = null
  previewUrl.value = null
  unreadable.value = false
  dicom.value = false
  uploaded.value = null
  busy.value = false
  error.value = ''
}

async function chooseFile(next) {
  clearFile()
  const mine = run
  const isOne = await isDicom(next)
  if (mine !== run) return
  dicom.value = isOne
  file.value = next
  previewUrl.value = URL.createObjectURL(next)
}

async function start() {
  const mine = ++run
  busy.value = true
  error.value = ''
  try {
    if (!uploaded.value) {
      const up = await uploadImage(file.value)
      if (mine !== run) return
      uploaded.value = up
    }
    const analysis = await analyze(uploaded.value.id)
    if (mine !== run) return
    duplicate.value = Boolean(uploaded.value.duplicate_of)
    result.value = analysis
    clearFile()
    await router.push({ name: 'new', query: { analysis: analysis.id } })
    await nextTick()
    window.scrollTo(0, 0)
    resultHeading.value?.focus()
  } catch (err) {
    if (mine !== run) return
    if (err.status === 404 || err.status === 410) uploaded.value = null
    error.value = err.message
    busy.value = false
  }
}

async function loadResult(id) {
  loadError.value = ''
  if (!id) {
    result.value = null
    duplicate.value = false
    return
  }
  if (result.value?.id === id) return
  result.value = null
  duplicate.value = false
  try {
    const analysis = await getAnalysis(id)
    if (analysisId.value === id) result.value = analysis
  } catch (err) {
    if (analysisId.value === id) loadError.value = err.message
  }
}

async function checkService() {
  try {
    const health = await getHealth()
    if (!health.model_loaded) serviceProblem.value = 'The model is not loaded, so images cannot be analyzed.'
    else if (health.database !== 'ok') serviceProblem.value = 'The database is not reachable, so results cannot be saved.'
    else serviceProblem.value = ''
  } catch (err) {
    serviceProblem.value = err.message
  }
}

function addFeedback(saved) {
  result.value = { ...result.value, feedback: [...result.value.feedback, saved] }
}

watch(analysisId, loadResult, { immediate: true })
onMounted(checkService)
onBeforeUnmount(clearFile)
</script>

<template>
  <template v-if="analysisId">
    <div class="page-head">
      <h1 ref="resultHeading" tabindex="-1" class="file-name">
        {{ result ? result.original_filename : 'Analysis' }}
      </h1>
      <RouterLink class="btn" to="/analyze">Analyze another X-ray</RouterLink>
    </div>

    <template v-if="result">
      <div class="layout">
        <AnalysisViewer :key="result.id" ref="viewer" :analysis="result" />
        <div class="side-column">
          <ResultPanel
            :analysis="result"
            @show-detection="viewer.show('detection')"
            @show-report="report.show()"
          />
          <FeedbackPanel :key="result.id" :analysis="result" @saved="addFeedback" />
        </div>
      </div>
      <p v-if="duplicate" class="muted duplicate">
        This exact image was uploaded before.
        <RouterLink to="/history">See the history</RouterLink>
      </p>
      <ReportPanel ref="report" :analysis="result" />
    </template>
    <div v-else-if="loadError" class="notice notice-error" role="alert">
      <p>{{ loadError }}</p>
      <button type="button" class="btn" @click="loadResult(analysisId)">Try again</button>
    </div>
    <p v-else class="muted" role="status">Loading the analysis…</p>
  </template>

  <template v-else>
    <div class="page-head">
      <h1>New analysis</h1>
    </div>
    <div v-if="serviceProblem && !error" class="notice notice-error" role="alert">
      <p>{{ serviceProblem }}</p>
      <button type="button" class="btn" @click="checkService">Check again</button>
    </div>

    <UploadZone v-if="!file" @file="chooseFile" />

    <div v-else class="layout">
      <section class="panel preview" aria-label="Chosen image">
        <div v-if="dicom" class="no-preview">
          <p>No preview for DICOM files. The X-ray is shown with the result.</p>
        </div>
        <XrayFrame v-else :src="previewUrl" :alt="`Preview of ${file.name}`" @unreadable="unreadable = true" />
      </section>
      <section class="panel action" aria-live="polite">
        <h2 class="file-name">{{ file.name }}</h2>

        <div v-if="unreadable" class="notice notice-error">
          <p>This file is not a readable image. Choose a JPG, PNG or DICOM X-ray.</p>
        </div>
        <div v-else-if="busy" class="analyzing">
          <p class="analyzing-title">Analyzing the X-ray…</p>
          <div class="progress" aria-hidden="true"><i></i></div>
          <p class="muted">This usually takes a few seconds.</p>
        </div>
        <div v-else-if="error" class="notice notice-error" role="alert">
          <p>{{ error }}</p>
        </div>
        <p v-else>{{ dicom ? 'The DICOM file is ready.' : 'The image is ready.' }}</p>

        <button v-if="!unreadable && !busy" type="button" class="btn btn-primary btn-big" @click="start">
          {{ error ? 'Try again' : 'Analyze' }}
        </button>
        <button type="button" class="btn" @click="clearFile">
          {{ busy ? 'Cancel' : 'Choose another image' }}
        </button>
      </section>
    </div>
  </template>
</template>

<style scoped>
.layout {
  --viewer-height: max(30rem, calc(100dvh - 7.5rem));
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 27rem);
  gap: var(--space-md);
  align-items: start;
}
.side-column {
  display: grid;
  gap: var(--space-md);
}
.preview {
  height: var(--viewer-height);
  padding: var(--space-md);
}
.no-preview {
  display: grid;
  place-content: center;
  height: 100%;
  padding: var(--space-md);
  border-radius: var(--radius-control);
  background: var(--color-panel-2);
  text-align: center;
}
.action {
  display: grid;
  gap: var(--space-md);
}
.file-name {
  overflow-wrap: anywhere;
}
h1:focus {
  outline: none;
}
h1:focus-visible {
  outline: 2px solid var(--color-focus);
}
.analyzing {
  display: grid;
  gap: var(--space-sm);
}
.analyzing-title {
  font-family: var(--font-display);
  font-size: var(--text-2xl);
  font-weight: var(--display-weight);
}
.progress {
  height: 10px;
  overflow: hidden;
  border-radius: 5px;
  background: var(--color-accent-soft);
}
.progress i {
  display: block;
  width: 40%;
  height: 100%;
  border-radius: 5px;
  background: var(--color-accent);
  animation: slide 1.2s ease-in-out infinite alternate;
}
@keyframes slide {
  to {
    transform: translateX(150%);
  }
}
@media (prefers-reduced-motion: reduce) {
  .progress i {
    width: 100%;
    animation: none;
  }
}
@media print {
  .page-head,
  .layout,
  .duplicate {
    display: none;
  }
}
@media (max-width: 60rem) {
  .layout {
    --viewer-height: 70dvh;
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>

<script setup>
import { computed, nextTick, ref } from 'vue'

import { fileUrl } from '../api.js'
import {
  dateTime,
  detectionReport,
  detectionsOf,
  feedbackText,
  latestFeedback,
  percent,
  reviewReport,
  verdictOf,
} from '../format.js'
import DetectionBoxes from './DetectionBoxes.vue'
import XrayFrame from './XrayFrame.vue'

const props = defineProps({ analysis: { type: Object, required: true } })

const root = ref(null)
const heading = ref(null)
const pictures = ref(null)
const preparing = ref(false)

function show() {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  root.value.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
  heading.value.focus({ preventScroll: true })
}
defineExpose({ show })

const detections = computed(() => detectionsOf(props.analysis))

const rows = computed(() => {
  const a = props.analysis
  const verdict = verdictOf(a)
  const feedback = latestFeedback(a.feedback)
  const model = a.model_checkpoint.split(/[\\/]/).at(-1)
  const epoch = a.checkpoint_epoch === null ? '' : `, epoch ${a.checkpoint_epoch}`
  return [
    ['Image', a.original_filename],
    ['Analyzed', dateTime(a.created_at)],
    ['Analysis ID', a.id],
    ...(a.looks_like_xray ? [] : [['Warning', a.input_warning]]),
    ['Finding', `${verdict.label}. ${verdict.explain}`],
    ['Estimated chance of a fracture', percent(a.probability)],
    ['Doctor review', reviewReport(a)],
    ['Detection', detectionReport(a)],
    ['Doctor feedback', feedback ? feedbackText(feedback) : 'None yet'],
    ['Model', `DenseNet121 (${model}${epoch}), answered in ${a.inference_ms} ms`],
  ]
})

const LOAD_LIMIT_MS = 8000

const settled = (img) =>
  img.complete
    ? Promise.resolve()
    : new Promise((done) => {
        img.addEventListener('load', done, { once: true })
        img.addEventListener('error', done, { once: true })
      })

async function save() {
  preparing.value = true
  const images = [...pictures.value.querySelectorAll('img')]
  await Promise.race([
    Promise.all(images.map((img) => settled(img).then(() => img.decode().catch(() => {})))),
    new Promise((done) => setTimeout(done, LOAD_LIMIT_MS)),
  ])
  preparing.value = false
  await nextTick()
  const title = document.title
  document.title = `OrthoAI report ${props.analysis.original_filename.replace(/\.[^.]+$/, '')}`
  window.addEventListener('afterprint', () => (document.title = title), { once: true })
  window.print()
}
</script>

<template>
  <section ref="root" class="panel report" aria-labelledby="report-title">
    <p class="wordmark on-paper">OrthoAI</p>
    <div class="head">
      <h2 id="report-title" ref="heading" tabindex="-1">Preliminary report</h2>
      <button type="button" class="btn" :disabled="preparing" @click="save">
        {{ preparing ? 'Preparing…' : 'Save as PDF' }}
      </button>
    </div>
    <div ref="pictures" class="pictures on-paper">
      <figure>
        <div class="picture">
          <XrayFrame :src="fileUrl(analysis.image_url)" alt="X-ray">
            <DetectionBoxes v-if="detections?.length" :boxes="detections" />
          </XrayFrame>
        </div>
        <figcaption>
          <template v-if="detections?.length">X-ray. A box shows where YOLO, a separate model, sees a fracture.</template>
          <template v-else-if="detections">X-ray. YOLO marked no area.</template>
          <template v-else>X-ray. YOLO is not available for this image.</template>
        </figcaption>
      </figure>
      <figure v-if="analysis.gradcam_url">
        <div class="picture">
          <XrayFrame
            :src="fileUrl(analysis.image_url)"
            alt="X-ray"
            :overlay="fileUrl(analysis.gradcam_url)"
            overlay-alt="Heatmap over the X-ray"
            show-overlay
          />
        </div>
        <figcaption>Heatmap (Grad-CAM): what influenced the answer, not an exact place.</figcaption>
      </figure>
    </div>
    <dl>
      <div v-for="[term, value] in rows" :key="term">
        <dt>{{ term }}</dt>
        <dd :class="{ finding: term === 'Finding' }">{{ value }}</dd>
      </div>
    </dl>
    <p class="muted disclaimer">{{ analysis.disclaimer }}</p>
  </section>
</template>

<style scoped>
.report {
  display: grid;
  gap: var(--space-md);
  scroll-margin-top: var(--space-md);
}
.head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
}
h2:focus {
  outline: none;
}
.on-paper {
  display: none;
}
dl {
  margin: 0;
}
dl > div {
  display: grid;
  grid-template-columns: 16rem minmax(0, 1fr);
  gap: var(--space-2xs) var(--space-md);
  padding-block: var(--space-sm);
  border-top: 1px solid var(--color-border);
}
dt {
  font-weight: 600;
}
dd {
  margin: 0;
  overflow-wrap: anywhere;
}
.report > p {
  max-width: none;
}
@media (max-width: 40rem) {
  dl > div {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media print {
  .report {
    gap: 4mm;
    font-size: 10.5pt;
    line-height: 1.35;
  }
  .wordmark.on-paper {
    display: block;
    font-family: var(--font-display);
    font-size: 13pt;
    font-weight: var(--display-weight);
  }
  h2 {
    font-size: 19pt;
  }
  .wordmark + .head {
    margin-top: -3mm;
  }
  .pictures.on-paper {
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: minmax(0, 1fr);
    gap: 5mm;
    print-color-adjust: exact;
  }
  figure {
    margin: 0;
  }
  .picture {
    height: 92mm;
  }
  .picture :deep(.stage) {
    place-items: start;
    border-radius: 0;
    background: none;
    color: var(--color-text);
  }
  .picture :deep(.missing) {
    border: 1px solid var(--color-field-edge);
    background: var(--color-panel);
  }
  figcaption {
    margin-top: 1.5mm;
    font-size: 9pt;
  }
  dl > div {
    grid-template-columns: 48mm minmax(0, 1fr);
    padding-block: 1.6mm;
    break-inside: avoid;
  }
  .finding {
    font-weight: 700;
  }
  .disclaimer {
    padding: 3mm;
    border: 1.5pt solid var(--color-text);
    color: var(--color-text);
    font-weight: 600;
    break-inside: avoid;
  }
}
</style>

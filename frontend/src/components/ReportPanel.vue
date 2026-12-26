<script setup>
import { computed, ref } from 'vue'

import { dateTime, feedbackText, latestFeedback, percent, verdictOf } from '../format.js'

const props = defineProps({ analysis: { type: Object, required: true } })

const root = ref(null)
const heading = ref(null)

function show() {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  root.value.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
  heading.value.focus({ preventScroll: true })
}
defineExpose({ show })

const rows = computed(() => {
  const a = props.analysis
  const verdict = verdictOf(a)
  const feedback = latestFeedback(a.feedback)
  const model = a.model_checkpoint.split(/[\\/]/).at(-1)
  const epoch = a.checkpoint_epoch === null ? '' : `, epoch ${a.checkpoint_epoch}`
  return [
    ['Image', a.original_filename],
    ['Analyzed', dateTime(a.created_at)],
    ...(a.looks_like_xray ? [] : [['Warning', a.input_warning]]),
    ['Finding', `${verdict.label}. ${verdict.explain}`],
    ['Estimated chance of a fracture', percent(a.probability)],
    ['Model', `DenseNet121 (${model}${epoch}), answered in ${a.inference_ms} ms`],
    ['Doctor feedback', feedback ? feedbackText(feedback) : 'None yet'],
  ]
})
</script>

<template>
  <section ref="root" class="panel report" aria-labelledby="report-title">
    <h2 id="report-title" ref="heading" tabindex="-1">Preliminary report</h2>
    <dl>
      <div v-for="[term, value] in rows" :key="term">
        <dt>{{ term }}</dt>
        <dd>{{ value }}</dd>
      </div>
    </dl>
    <p class="muted">{{ analysis.disclaimer }}</p>
  </section>
</template>

<style scoped>
.report {
  display: grid;
  gap: var(--space-md);
  scroll-margin-top: var(--space-md);
}
h2:focus {
  outline: none;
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
</style>

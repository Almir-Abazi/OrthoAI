<script setup>
import { computed } from 'vue'

import { detectionsOf, detectionText, percent, verdictOf } from '../format.js'
import ConfidenceBar from './ConfidenceBar.vue'

const props = defineProps({ analysis: { type: Object, required: true } })
defineEmits(['show-detection', 'show-report'])
const verdict = computed(() => verdictOf(props.analysis))
</script>

<template>
  <section class="panel result" aria-label="Result">
    <div v-if="!analysis.looks_like_xray" class="notice notice-error not-xray" role="alert">
      <h2>This does not look like an X-ray</h2>
      <p>{{ analysis.input_warning }}</p>
    </div>
    <div class="state" :class="verdict.tone">
      <h2 class="verdict">{{ verdict.label }}</h2>
      <p>{{ verdict.explain }}</p>
    </div>
    <p class="figure">
      <strong>{{ percent(analysis.probability) }}</strong>
      <span>estimated chance of a fracture</span>
    </p>
    <ConfidenceBar :probability="analysis.probability" :lo="analysis.review_lo" :hi="analysis.review_hi" />
    <div class="actions">
      <button v-if="detectionsOf(analysis)" type="button" class="btn" @click="$emit('show-detection')">
        {{ detectionText(analysis) }}
      </button>
      <p v-else class="muted">{{ detectionText(analysis) }}</p>
      <button type="button" class="btn" @click="$emit('show-report')">View report</button>
    </div>
  </section>
</template>

<style scoped>
.result {
  display: grid;
  gap: var(--space-md);
}
.actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: var(--space-xs);
}
.actions p {
  flex: 1 1 auto;
}
.actions .btn {
  flex: 1 1 auto;
  padding-inline: var(--space-md);
}
.state {
  display: grid;
  gap: var(--space-xs);
  padding: var(--space-md);
  border-radius: var(--radius-control);
}
.verdict {
  font-size: var(--text-3xl);
  line-height: 1.1;
}
.not-xray {
  gap: var(--space-xs);
}
.not-xray h2 {
  color: var(--color-fracture);
  font-size: var(--text-2xl);
}
.plain {
  background: var(--color-panel-2);
}
.plain .verdict {
  color: var(--color-muted);
  font-size: var(--text-xl);
}
.fracture {
  background: var(--color-fracture-soft);
}
.fracture .verdict {
  color: var(--color-fracture);
}
.clear {
  background: var(--color-clear-soft);
}
.clear .verdict {
  color: var(--color-clear);
}
.review {
  background: var(--color-review-soft);
}
.review .verdict {
  color: var(--color-review);
}
.figure {
  display: flex;
  align-items: center;
  gap: var(--space-md);
  font-size: var(--text-lg);
  line-height: 1.3;
}
.figure strong {
  font-family: var(--font-display);
  font-size: var(--text-figure);
  font-variant-numeric: tabular-nums;
  font-weight: var(--display-weight);
  letter-spacing: var(--tracking-display);
  line-height: 1;
}
</style>

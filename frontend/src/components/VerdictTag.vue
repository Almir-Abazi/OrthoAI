<script setup>
import { computed } from 'vue'

import { verdictOf } from '../format.js'

const props = defineProps({ analysis: { type: Object, required: true } })
const verdict = computed(() => verdictOf(props.analysis))
</script>

<template>
  <span class="tag" :class="verdict.tone">{{ verdict.label }}</span>
</template>

<style scoped>
.tag {
  display: inline-block;
  padding: var(--space-2xs) var(--space-sm);
  border-radius: var(--radius-control);
  font-weight: 600;
  white-space: nowrap;
}
.fracture {
  background: var(--color-fracture-soft);
  color: var(--color-fracture);
}
.clear {
  background: var(--color-clear-soft);
  color: var(--color-clear);
}
.plain {
  background: var(--color-panel-2);
  color: var(--color-muted);
}
.review {
  background: var(--color-review-soft);
  color: var(--color-review);
}
</style>

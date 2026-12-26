<script setup>
import { computed } from 'vue'

import { hasReviewBand, percent, reviewRule } from '../format.js'

const props = defineProps({
  probability: { type: Number, required: true },
  lo: { type: Number, required: true },
  hi: { type: Number, required: true },
})

const hasBand = computed(() => hasReviewBand(props.lo, props.hi))
const rule = computed(() => reviewRule(props.lo, props.hi))
</script>

<template>
  <div>
    <div class="track" role="img" :aria-label="`${percent(probability)} on a scale from 0 to 100%. ${rule}`">
      <i v-if="hasBand" class="band" :style="{ left: `${lo * 100}%`, right: `${(1 - hi) * 100}%` }"></i>
      <i v-else class="line" :style="{ left: `${hi * 100}%` }"></i>
      <i class="mark" :style="{ '--at': probability }"></i>
    </div>
    <div class="ends" aria-hidden="true"><span>No fracture</span><span>Fracture</span></div>
    <p class="muted">{{ rule }}</p>
  </div>
</template>

<style scoped>
.track {
  position: relative;
  container-type: inline-size;
  height: 20px;
  margin-block: var(--space-xs);
  border: 1px solid var(--color-field-edge);
  border-radius: var(--radius-control);
  background: var(--color-panel-2);
}
.band,
.line,
.mark {
  position: absolute;
}
.band {
  inset-block: 0;
  background: var(--color-review-band);
}
.line {
  inset-block: 0;
  border-left: 2px dashed var(--color-field-edge);
  translate: -50% 0;
}
.mark {
  inset-block: -7px;
  left: 0;
  width: 8px;
  border: 1px solid var(--color-panel);
  border-radius: 4px;
  background: var(--color-text);
  translate: calc(var(--at) * 100cqw - 50%) 0;
  animation: arrive var(--dur-long) var(--ease-out);
}
@keyframes arrive {
  from {
    translate: -50% 0;
  }
}
.ends {
  display: flex;
  justify-content: space-between;
  font-weight: 600;
}
</style>

<script setup>
import { percent } from '../format.js'

defineProps({ boxes: { type: Array, required: true } })

const place = (box) => ({
  left: `${box.x0 * 100}%`,
  top: `${box.y0 * 100}%`,
  width: `${(box.x1 - box.x0) * 100}%`,
  height: `${(box.y1 - box.y0) * 100}%`,
})
</script>

<template>
  <div v-for="(box, i) in boxes" :key="i" class="box" :style="place(box)">
    <span class="label" :class="{ below: box.y0 < 0.1, end: box.x0 > 0.6 }">
      <span class="visually-hidden">Possible fracture, confidence </span>{{ percent(box.confidence) }}
    </span>
  </div>
</template>

<style scoped>
.box {
  position: absolute;
  border-radius: 1px;
  box-shadow:
    0 0 0 1px var(--color-viewer),
    0 0 0 4px var(--color-detection),
    0 0 0 5px var(--color-viewer);
  animation: settle 360ms var(--ease-out);
}
@keyframes settle {
  from {
    opacity: 0;
    scale: 1.25;
  }
}
@media print {
  .box {
    animation: none;
  }
}
.label {
  position: absolute;
  bottom: calc(100% + 5px);
  left: -4px;
  padding: 0 var(--space-xs);
  border-radius: 4px;
  background: var(--color-detection);
  box-shadow: 0 0 0 1px var(--color-viewer);
  color: var(--color-viewer);
  font-size: var(--text-md);
  font-weight: 700;
  white-space: nowrap;
}
.label.below {
  top: calc(100% + 5px);
  bottom: auto;
}
.label.end {
  right: -4px;
  left: auto;
}
.visually-hidden {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
}
</style>

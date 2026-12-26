<script setup>
import { computed, ref } from 'vue'

import { fileUrl } from '../api.js'
import { detectionsOf, originalCaption } from '../format.js'
import DetectionBoxes from './DetectionBoxes.vue'
import XrayFrame from './XrayFrame.vue'

const props = defineProps({ analysis: { type: Object, required: true } })

const detections = computed(() => detectionsOf(props.analysis))

const yolo = ref(false)
const gradcam = ref(false)
const heatmapFailed = ref(false)

const root = ref(null)
const yoloInput = ref(null)

function showYolo() {
  yolo.value = true
  root.value.scrollIntoView({ block: 'nearest' })
  yoloInput.value.focus({ preventScroll: true })
}
defineExpose({ showYolo })
</script>

<template>
  <section ref="root" class="panel viewer" aria-label="X-ray">
    <fieldset class="layers">
      <legend class="visually-hidden">Show on the X-ray</legend>
      <label class="layer" :class="{ off: !detections }">
        <input ref="yoloInput" v-model="yolo" type="checkbox" name="yolo" :disabled="!detections" />
        {{ detections ? 'YOLO' : 'YOLO: not available' }}
      </label>
      <label v-if="analysis.gradcam_url" class="layer">
        <input v-model="gradcam" type="checkbox" name="gradcam" />
        Grad-CAM
      </label>
    </fieldset>
    <XrayFrame
      class="view"
      :src="fileUrl(analysis.image_url)"
      :alt="`X-ray ${analysis.original_filename}`"
      :overlay="fileUrl(analysis.gradcam_url)"
      :overlay-alt="`Heatmap over X-ray ${analysis.original_filename}`"
      :show-overlay="gradcam"
      @overlay-failed="heatmapFailed = true"
    >
      <Transition name="fade">
        <div v-if="yolo && detections?.length" class="boxes"><DetectionBoxes :boxes="detections" /></div>
      </Transition>
    </XrayFrame>
    <div class="caption muted" role="status">
      <p v-if="yolo && detections?.length">Red box: where YOLO, a separate model, sees a fracture, with its confidence.</p>
      <p v-else-if="yolo && detections">YOLO: no area marked. This does not rule out a fracture.</p>
      <p v-if="gradcam && !heatmapFailed">Heatmap: what influenced the answer, not an exact place.</p>
      <p v-if="!yolo && !gradcam">{{ originalCaption(analysis) }}</p>
    </div>
  </section>
</template>

<style scoped>
.viewer {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  grid-template-rows: auto minmax(0, 1fr) auto;
  gap: var(--space-sm);
  height: var(--viewer-height);
  container-type: inline-size;
  padding: var(--space-md);
}
.layers {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
  justify-self: start;
  min-width: 0;
  margin: 0;
  padding: 3px;
  border: 0;
  border-radius: calc(var(--radius-button-big) + 9px);
  background: var(--color-accent-soft);
}
.layer {
  display: flex;
  align-items: center;
  gap: var(--space-xs);
  min-height: 44px;
  padding-inline: var(--space-sm) var(--space-md);
  border: 1px solid transparent;
  border-radius: var(--radius-pill);
  color: var(--color-muted);
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition:
    background-color var(--dur-micro) var(--ease-out),
    color var(--dur-micro) var(--ease-out);
}
.layer input {
  width: 20px;
  height: 20px;
  margin: 0;
  accent-color: var(--color-accent);
  cursor: inherit;
}
.layer:has(:checked) {
  border-color: var(--color-field-edge);
  background: var(--color-panel);
  color: var(--color-text);
}
.layer:has(:focus-visible) {
  outline: 2px solid var(--color-focus);
  outline-offset: 2px;
}
.layer input:focus-visible {
  outline: none;
}
.layer.off {
  cursor: not-allowed;
}
@media (hover: hover) {
  .layer:not(.off):hover {
    color: var(--color-text);
  }
}
.view {
  min-height: 0;
}
.boxes {
  position: absolute;
  inset: 0;
}
.fade-enter-active,
.fade-leave-active {
  transition: opacity var(--dur-micro) linear;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
.caption {
  min-height: 2lh;
}
.caption p {
  max-width: none;
}
@container (max-width: 36rem) {
  .caption {
    min-height: 5lh;
  }
}
</style>

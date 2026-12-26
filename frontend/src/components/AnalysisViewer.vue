<script setup>
import { computed, ref } from 'vue'

import { fileUrl } from '../api.js'
import { detectionsOf, originalCaption } from '../format.js'
import DetectionBoxes from './DetectionBoxes.vue'
import XrayFrame from './XrayFrame.vue'

const props = defineProps({ analysis: { type: Object, required: true } })

const detections = computed(() => detectionsOf(props.analysis))

const TABS = [
  { id: 'original', label: 'Original' },
  { id: 'gradcam', label: 'Grad-CAM' },
  { id: 'detection', label: 'Detection' },
]
const active = ref('original')
const buttons = ref([])
const root = ref(null)

function show(id) {
  active.value = id
  root.value.scrollIntoView({ block: 'nearest' })
  buttons.value[TABS.findIndex((t) => t.id === id)].focus({ preventScroll: true })
}
defineExpose({ show })

function move(step) {
  const next = (TABS.findIndex((t) => t.id === active.value) + step + TABS.length) % TABS.length
  active.value = TABS[next].id
  buttons.value[next].focus()
}
</script>

<template>
  <section ref="root" class="panel viewer" aria-label="X-ray">
    <div
      class="tabs"
      :style="{ '--at': TABS.findIndex((t) => t.id === active) }"
      role="tablist"
      aria-label="X-ray view"
      @keydown.right.prevent="move(1)"
      @keydown.left.prevent="move(-1)"
    >
      <button
        v-for="tab in TABS"
        :id="`tab-${tab.id}`"
        :key="tab.id"
        ref="buttons"
        type="button"
        role="tab"
        class="tab"
        aria-controls="xray-view"
        :aria-selected="active === tab.id"
        :tabindex="active === tab.id ? 0 : -1"
        @click="active = tab.id"
      >
        {{ tab.label }}
      </button>
    </div>
    <div id="xray-view" class="view" role="tabpanel" :aria-labelledby="`tab-${active}`">
      <Transition name="fade">
        <div v-if="active === 'detection' && !detections" class="unavailable">
          <h2>Detection is not available</h2>
          <p>No detection model has checked this image.</p>
        </div>
      </Transition>
      <Transition name="fade">
        <XrayFrame
          v-show="active !== 'detection' || detections"
          :src="fileUrl(analysis.image_url)"
          :alt="`X-ray ${analysis.original_filename}`"
          :overlay="fileUrl(analysis.gradcam_url)"
          :overlay-alt="`Heatmap over X-ray ${analysis.original_filename}`"
          :show-overlay="active === 'gradcam'"
        >
          <DetectionBoxes v-if="active === 'detection' && detections" :boxes="detections" />
        </XrayFrame>
      </Transition>
    </div>
    <p class="caption muted">
      <template v-if="active === 'gradcam'">
        Red shows what influenced the answer, not an exact place.
      </template>
      <template v-else-if="active === 'original'">{{ originalCaption(analysis) }}</template>
      <template v-else-if="detections?.length">
        A box shows where the detection model sees a fracture. The number is its confidence.
      </template>
      <template v-else-if="detections">
        The detection model marked nothing. This does not rule out a fracture.
      </template>
    </p>
  </section>
</template>

<style scoped>
.viewer {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  grid-template-rows: auto minmax(0, 1fr) auto;
  gap: var(--space-sm);
  height: var(--viewer-height);
  padding: var(--space-md);
}
.tabs {
  position: relative;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  justify-self: start;
  padding: 3px;
  border-radius: var(--radius-pill);
  background: var(--color-accent-soft);
}
.tabs::before {
  position: absolute;
  inset-block: 3px;
  left: 3px;
  width: calc((100% - 6px) / 3);
  border: 1px solid var(--color-field-edge);
  border-radius: var(--radius-pill);
  background: var(--color-panel);
  content: '';
  translate: calc(var(--at) * 100%) 0;
  transition: translate var(--dur-short) var(--ease-out);
}
.tab {
  position: relative;
  min-height: 44px;
  padding-inline: var(--space-md);
  border: 0;
  border-radius: var(--radius-pill);
  background: transparent;
  color: var(--color-muted);
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: color var(--dur-micro) var(--ease-out);
}
.tab:active,
.tab[aria-selected='true'] {
  color: var(--color-text);
}
@media (hover: hover) {
  .tab:hover {
    color: var(--color-text);
  }
}
@media (max-width: 24rem) {
  .tab {
    padding-inline: var(--space-xs);
  }
}
@media (max-width: 22rem) {
  .tab {
    padding-inline: 0;
    font-size: var(--text-sm);
  }
}
.view {
  display: grid;
  grid-template: minmax(0, 1fr) / minmax(0, 1fr);
  min-height: 0;
}
.view > * {
  grid-area: 1 / 1;
}
.fade-enter-active,
.fade-leave-active {
  transition: opacity var(--dur-short) linear;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
.unavailable {
  display: grid;
  place-content: center;
  justify-items: center;
  gap: var(--space-xs);
  height: 100%;
  padding: var(--space-md);
  border-radius: var(--radius-control);
  background: var(--color-panel-2);
  text-align: center;
}
.caption {
  min-height: 1lh;
  max-width: none;
}
</style>

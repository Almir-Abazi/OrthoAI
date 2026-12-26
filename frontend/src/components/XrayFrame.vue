<script setup>
import { ref, watch } from 'vue'

const props = defineProps({
  src: { type: String, required: true },
  alt: { type: String, required: true },
  overlay: { type: String, default: null },
  overlayAlt: { type: String, default: '' },
  showOverlay: { type: Boolean, default: false },
})
const emit = defineEmits(['unreadable', 'overlay-failed'])

const ratio = ref(null)
const overlayFailed = ref(false)
const imageFailed = ref(false)

watch(() => props.src, () => {
  ratio.value = null
  imageFailed.value = false
})
watch(() => props.overlay, () => (overlayFailed.value = false))

function onLoad(event) {
  ratio.value = event.target.naturalWidth / event.target.naturalHeight
}
function onError() {
  imageFailed.value = true
  emit('unreadable')
}
function onOverlayError() {
  overlayFailed.value = true
  emit('overlay-failed')
}
</script>

<template>
  <div class="stage">
    <p v-if="imageFailed" class="missing">The image cannot be shown.</p>
    <div v-else class="frame" :class="{ ready: ratio }" :style="{ '--ratio': ratio ?? 1 }">
      <img
        :src="src"
        :alt="alt"
        :aria-hidden="(showOverlay && !overlayFailed) || undefined"
        @load="onLoad"
        @error="onError"
      />
      <img
        v-if="overlay && !overlayFailed"
        class="overlay"
        :class="{ shown: showOverlay }"
        :src="overlay"
        :alt="overlayAlt"
        decoding="sync"
        @error="onOverlayError"
      />
      <slot />
    </div>
    <p v-if="showOverlay && overlayFailed" class="missing over">The heatmap could not be loaded.</p>
  </div>
</template>

<style scoped>
.stage {
  position: relative;
  display: grid;
  place-items: center;
  width: 100%;
  height: 100%;
  overflow: hidden;
  border-radius: var(--radius-control);
  background: var(--color-viewer);
  color: var(--color-viewer-ink);
  container-type: size;
}
.frame {
  position: relative;
  width: min(100cqw, 100cqh * var(--ratio));
  aspect-ratio: var(--ratio);
  visibility: hidden;
}
.frame.ready {
  visibility: visible;
}
img {
  width: 100%;
  height: 100%;
  object-fit: fill;
}
.overlay {
  position: absolute;
  inset: 0;
  opacity: 0;
  visibility: hidden;
  transition:
    opacity var(--dur-micro) linear,
    visibility var(--dur-micro);
}
.overlay.shown {
  opacity: 1;
  visibility: inherit;
}
.missing {
  padding: var(--space-md);
}
.over {
  position: absolute;
  inset-block-end: 0;
  background: var(--color-viewer);
}
</style>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import DetectionBoxes from './DetectionBoxes.vue'

const props = defineProps({
  hand: { type: String, required: true },
  heat: { type: String, default: null },
  boxes: { type: Array, default: () => [] },
  ratio: { type: Number, required: true },
})

const playing = ref(false)
const heatReady = ref(false)
const picture = ref(null)
const hasBoxes = computed(() => props.boxes.length > 0)

let frame = 0
const canTilt = window.matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)')

function lean(event) {
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(() => {
    const el = picture.value
    if (!el || !canTilt.matches) return
    el.style.setProperty('--turn', `${((event.clientX / window.innerWidth) * 2 - 1) * 9}deg`)
    el.style.setProperty('--nod', `${(1 - (event.clientY / window.innerHeight) * 2) * 5}deg`)
  })
}
onMounted(() => window.addEventListener('pointermove', lean, { passive: true }))
onBeforeUnmount(() => {
  window.removeEventListener('pointermove', lean)
  cancelAnimationFrame(frame)
})
</script>

<template>
  <figure class="scene" :class="{ playing, boxed: hasBoxes }" :style="{ '--ratio': ratio }">
    <div class="space">
      <div class="enter">
        <div ref="picture" class="picture">
          <img class="shadow" :src="hand" alt="" />
          <img class="hand" :src="hand" alt="X-ray of a hand and forearm, shown as dark bones" @load="playing = true" />
          <img v-if="heat" class="heat" :src="heat" alt="" @load="heatReady = true" />
          <div v-if="hasBoxes" class="boxes" aria-hidden="true"><DetectionBoxes :boxes="boxes" /></div>
        </div>
      </div>
    </div>
    <figcaption>
      <span v-if="hasBoxes" class="say say-boxes">YOLO: where it sees a fracture</span>
      <span v-if="heatReady" class="say say-heat">Grad-CAM: what influenced the answer</span>
      <span v-if="hasBoxes || heatReady" class="say-last">Real output on a test X-ray. A good example.</span>
    </figcaption>
  </figure>
</template>

<style scoped>
.scene {
  --boxes-at: 1.2s;
  --heat-at: 1.3s;
  --layer-time: 2.1s;
  --end-at: 3.4s;
  display: grid;
  justify-items: center;
  gap: var(--space-sm);
  margin: 0;
}
.scene.boxed {
  --heat-at: 3.3s;
  --end-at: 5.4s;
}
.space {
  height: var(--scene-height);
  max-width: 100%;
  aspect-ratio: var(--ratio);
  perspective: 1100px;
}
.enter,
.picture {
  position: relative;
  width: 100%;
  height: 100%;
  transform-style: preserve-3d;
}
.picture {
  transform: rotateY(var(--turn, 0deg)) rotateX(var(--nod, 0deg));
  transition: transform 260ms var(--ease-out);
}
.picture > * {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.shadow {
  opacity: 0.22;
  filter: blur(14px);
  transform: translate3d(22px, 26px, -70px);
}
.heat,
.boxes,
.say {
  opacity: 0;
}
.playing .enter {
  animation: enter 1.1s var(--ease-out);
}
.playing .hand,
.playing .shadow {
  animation: appear 500ms linear;
}
.playing .boxes {
  animation: show var(--layer-time) linear var(--boxes-at);
}
.playing .boxes :deep(.box) {
  animation: settle 360ms var(--ease-out) var(--boxes-at);
}
.playing .heat {
  animation: show var(--layer-time) linear var(--heat-at);
}
.playing .say-boxes {
  animation: show var(--layer-time) linear var(--boxes-at);
}
.playing .say-heat {
  animation: show var(--layer-time) linear var(--heat-at);
}
.playing .say-last {
  animation: appear 300ms linear var(--end-at) backwards;
}
@keyframes enter {
  from {
    transform: translateY(36px) rotateY(-32deg) rotateX(12deg) scale(0.94);
  }
}
@keyframes settle {
  from {
    opacity: 0;
    scale: 1.25;
  }
}
@keyframes show {
  18%,
  82% {
    opacity: 1;
  }
}
@keyframes appear {
  from {
    opacity: 0;
  }
}
figcaption {
  display: grid;
  justify-items: center;
  font-weight: 600;
  text-align: center;
}
figcaption > * {
  grid-area: 1 / 1;
}
figcaption::after {
  grid-area: 1 / 1;
  content: '\200b';
}
.scene:not(.playing) .say-last {
  visibility: hidden;
}
@media (max-width: 60rem) {
  figcaption {
    order: -1;
  }
}
@media (max-width: 22rem) {
  figcaption {
    min-height: 2lh;
  }
}
@media (prefers-reduced-motion: reduce) {
  .scene .enter,
  .scene .picture > *,
  .scene .say,
  .scene .say-last {
    animation: none;
  }
  .say-last {
    visibility: hidden;
  }
}
</style>

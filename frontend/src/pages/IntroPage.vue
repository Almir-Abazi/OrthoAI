<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'

import DetectionBoxes from '../components/DetectionBoxes.vue'
import HeroScene from '../components/HeroScene.vue'
import { DISCLAIMER } from '../format.js'

const files = import.meta.glob('../assets/intro/*.{jpg,webp}', { eager: true, query: '?url', import: 'default' })
const picture = (name) => files[`../assets/intro/${name}.jpg`]

const xray = picture('xray')
const heatmap = picture('heatmap')
const detectionPicture = picture('detection')
const data = import.meta.glob('../assets/intro/*.json', { eager: true, import: 'default' })
const detection = data['../assets/intro/detection.json']
const hero = data['../assets/intro/hero.json']
const hand = files['../assets/intro/hero-hand.webp']
const heat = files['../assets/intro/hero-heat.webp']

const TEST = {
  total: 608,
  answered: 311,
  review: 297,
  correct: 281,
  fractures: 106,
  missed: 2,
  falseAlarms: 28,
  heatmapHits: 12,
}
const YOLO = { found: 45, right: 65 }

const page = ref(null)
let observer

onMounted(() => {
  if (!window.IntersectionObserver || matchMedia('(prefers-reduced-motion: reduce)').matches) return
  observer = new IntersectionObserver(
    (entries) => {
      for (const { target, isIntersecting, boundingClientRect } of entries) {
        if (isIntersecting) {
          if (target.classList.contains('waiting')) target.classList.replace('waiting', 'arriving')
          observer.unobserve(target)
        } else if (boundingClientRect.top > window.innerHeight) {
          target.classList.add('waiting')
        }
      }
    },
    { rootMargin: '0px 0px -8% 0px' },
  )
  for (const el of page.value.querySelectorAll('[data-reveal]')) observer.observe(el)
})
onBeforeUnmount(() => observer?.disconnect())
</script>

<template>
  <div ref="page" class="intro">
    <header class="wrap top">
      <span class="wordmark">OrthoAI</span>
      <nav aria-label="Main">
        <RouterLink class="quiet-link" to="/analyze">New analysis</RouterLink>
        <RouterLink class="quiet-link" to="/history">History</RouterLink>
      </nav>
    </header>

    <main>
      <section class="wrap hero" :class="{ 'no-picture': !hero || !hand }">
        <div class="hero-text">
          <h1>OrthoAI</h1>
          <p class="lead">It looks for broken bones in X-rays, and asks for a doctor when it is not sure.</p>
          <RouterLink class="btn btn-primary btn-big try" to="/analyze">Try it</RouterLink>
        </div>
        <HeroScene v-if="hero && hand" :hand="hand" :heat="heat" :boxes="hero.boxes" :ratio="hero.ratio" />
      </section>

      <section class="band">
        <div class="wrap" data-reveal>
          <h2>How it works</h2>
          <ol class="steps">
            <li>
              <h3>Upload an X-ray</h3>
              <p>A normal JPG or PNG picture is enough. DICOM works too.</p>
            </li>
            <li>
              <h3>The model analyzes it</h3>
              <p>It estimates the chance that a bone is broken.</p>
            </li>
            <li>
              <h3>An answer, or a doctor</h3>
              <p>Clear cases get an answer. Unsure ones are marked for a doctor.</p>
            </li>
          </ol>
        </div>
      </section>

      <section class="wrap split" data-reveal>
        <div class="text">
          <h2>Where is the fracture?</h2>
          <p v-if="detection && detectionPicture" class="lead">
            The box marks the place where the detection model (YOLO) sees a fracture. The number is its confidence.
          </p>
          <p v-if="detection && detectionPicture" class="muted">
            This is a good example. On the test X-rays it finds {{ YOLO.found }}% of the marked fractures, and
            {{ YOLO.right }}% of its boxes are right.
          </p>
          <p v-else class="lead">
            A second model (YOLO) is learning to draw a box around the place where it sees a fracture.
          </p>
        </div>
        <figure v-if="detection && detectionPicture" class="single" :style="{ '--ratio': detection.ratio }">
          <div class="boxed">
            <img :src="detectionPicture" alt="X-ray with a possible fracture marked by the detection model" />
            <DetectionBoxes :boxes="detection.boxes" />
          </div>
          <figcaption>Real model output on a test X-ray.</figcaption>
        </figure>
        <div v-else class="pending">
          <p class="pending-title">In training</p>
          <p>A real result will be shown here when the model is ready.</p>
        </div>
      </section>

      <section class="wrap split" data-reveal>
        <div class="text">
          <h2>What influenced the answer?</h2>
          <p class="lead">
            The heatmap (Grad-CAM) shows roughly what influenced the answer, not the exact place of the fracture.
          </p>
          <p class="muted">
            <template v-if="xray && heatmap">This is a good example. </template>The hottest point was inside the marked fracture in only
            {{ TEST.heatmapHits }} of {{ TEST.fractures }} test X-rays with a fracture.
          </p>
        </div>
        <div v-if="xray && heatmap" class="pair">
          <figure>
            <img :src="xray" alt="X-ray of a lower leg with a broken shin bone" />
            <figcaption>Original</figcaption>
          </figure>
          <figure>
            <img :src="heatmap" alt="The same X-ray with the warmest colors over the break" />
            <figcaption>Heatmap</figcaption>
          </figure>
        </div>
        <div v-else class="pending">
          <p>The example pictures are not included in this copy.</p>
        </div>
      </section>

      <section class="band">
        <div class="wrap split" data-reveal>
          <div class="text">
            <h2>It knows when it is not sure</h2>
            <p class="lead">
              When the chance of a fracture is not clearly low or high, it gives no answer. It says
              <span class="tag">Needs doctor review</span>
            </p>
          </div>
          <div class="results">
            <p>Tested on {{ TEST.total }} X-rays kept apart from training:</p>
            <div class="bar" aria-hidden="true">
              <i class="answered" :style="{ flexGrow: TEST.answered }"></i>
              <i class="review" :style="{ flexGrow: TEST.review }"></i>
            </div>
            <div class="bar-labels">
              <p><strong>{{ TEST.answered }}</strong> answered by the model</p>
              <p><strong>{{ TEST.review }}</strong> sent to a doctor, about half</p>
            </div>
            <ul>
              <li><strong>{{ TEST.correct }} of {{ TEST.answered }}</strong> answers were right</li>
              <li>
                <strong>{{ TEST.missed }} of {{ TEST.fractures }}</strong> fractures were wrongly answered as no fracture
              </li>
              <li><strong>{{ TEST.falseAlarms }}</strong> healthy X-rays were wrongly answered as a fracture</li>
            </ul>
          </div>
        </div>
      </section>

      <section class="wrap end" data-reveal>
        <h2>Try it with an X-ray</h2>
        <RouterLink class="btn btn-primary btn-big try" to="/analyze">Try it</RouterLink>
      </section>
    </main>

    <footer class="foot">
      <div class="wrap">
        <p>{{ DISCLAIMER }}</p>
        <p>
          X-rays from <a href="https://doi.org/10.6084/m9.figshare.22363012">FracAtlas</a> by Abedeen et al.,
          <a href="https://www.nature.com/articles/s41597-023-02432-4">Scientific Data, 2023</a>, under
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Resized and cropped; the heatmap was
          added by OrthoAI.
        </p>
      </div>
    </footer>
  </div>
</template>

<style scoped>
.wrap {
  width: 100%;
  max-width: 78rem;
  margin-inline: auto;
  padding-inline: var(--space-xl);
}
.top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-md);
  padding-block: var(--space-sm);
}
.wordmark {
  font-family: var(--font-display);
  font-size: var(--text-xl);
  font-weight: var(--display-weight);
  letter-spacing: var(--tracking-display);
}
nav {
  display: flex;
  gap: var(--space-lg);
}
nav a {
  display: flex;
  align-items: center;
  min-height: 44px;
  font-weight: 500;
}
@media screen {
  .waiting {
    opacity: 0;
    transform: translateY(20px);
  }
}
.arriving {
  transition:
    opacity var(--dur-long) var(--ease-out),
    transform var(--dur-long) var(--ease-out);
}
h2 {
  font-size: var(--text-3xl);
}
h3 {
  font-size: var(--text-xl);
}
.lead {
  max-width: 34ch;
  font-size: var(--text-xl);
  line-height: 1.4;
}
.try {
  min-width: 12rem;
}
.hero {
  --scene-height: clamp(26rem, calc(100dvh - 10.5rem), 50rem);
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: calc(var(--space-xl) * 2);
  align-items: center;
  padding-block: var(--space-md) calc(var(--space-xl) * 2);
}
.hero.no-picture {
  grid-template-columns: minmax(0, 1fr);
  padding-block: calc(var(--space-xl) * 3);
}
.hero-text {
  display: grid;
  gap: var(--space-lg);
  justify-items: start;
}
h1 {
  font-size: clamp(3.5rem, 8vw, 6.5rem);
  line-height: 1;
}
.band {
  padding-block: calc(var(--space-xl) * 2);
  background: var(--color-sidebar);
  border-block: 1px solid var(--color-border);
}
.steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--space-xl);
  margin: var(--space-xl) 0 0;
  padding: 0;
  list-style: none;
  counter-reset: step;
}
.steps li {
  display: grid;
  gap: var(--space-xs);
  align-content: start;
  font-size: var(--text-lg);
  counter-increment: step;
}
.steps li::before {
  color: var(--color-accent);
  font-family: var(--font-display);
  font-size: var(--text-3xl);
  font-weight: var(--display-weight);
  line-height: 1.1;
  content: counter(step);
}
.split {
  display: grid;
  grid-template-columns: minmax(0, 5fr) minmax(0, 8fr);
  gap: calc(var(--space-xl) * 1.5);
  align-items: center;
}
section.split {
  padding-block: calc(var(--space-xl) * 2);
}
section.split + section.split {
  padding-top: 0;
}
.text {
  display: grid;
  gap: var(--space-lg);
}
figure {
  margin: 0;
}
figure img {
  width: 100%;
  height: auto;
  border-radius: var(--radius-panel);
  background: var(--color-viewer);
}
figcaption {
  margin-top: var(--space-xs);
  font-weight: 600;
}
.single {
  width: min(100%, 40rem * var(--ratio));
}
.boxed {
  position: relative;
}
.pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--space-md);
}
.pending {
  display: grid;
  gap: var(--space-xs);
  align-content: center;
  justify-items: center;
  min-height: 18rem;
  padding: var(--space-lg);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-panel);
  background: var(--color-panel-2);
  color: var(--color-muted);
  text-align: center;
}
.pending-title {
  color: var(--color-text);
  font-family: var(--font-display);
  font-size: var(--text-2xl);
  font-weight: var(--display-weight);
}
.tag {
  display: inline-block;
  padding: 0 var(--space-sm);
  border-radius: var(--radius-control);
  background: var(--color-review-soft);
  color: var(--color-review);
  font-weight: 600;
  white-space: nowrap;
}
.results {
  display: grid;
  gap: var(--space-md);
  font-size: var(--text-lg);
}
.bar {
  display: flex;
  gap: 4px;
  height: 3rem;
}
.bar i {
  flex-basis: 0;
  border-radius: var(--radius-control);
}
.answered {
  background: var(--color-accent);
}
.review {
  background: var(--color-review-band);
}
.bar-labels {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--space-md);
}
.results ul {
  display: grid;
  gap: var(--space-sm);
  margin: 0;
  padding: var(--space-md) 0 0;
  border-top: 1px solid var(--color-border);
  list-style: none;
}
.results strong {
  font-family: var(--font-display);
  font-size: var(--text-xl);
}
.end {
  display: grid;
  gap: var(--space-lg);
  justify-items: start;
  padding-block: calc(var(--space-xl) * 2);
}
.foot {
  padding-block: var(--space-lg);
  border-top: 1px solid var(--color-border);
  color: var(--color-muted);
}
.foot p {
  max-width: 75ch;
}
.foot p + p {
  margin-top: var(--space-xs);
}
@media (max-width: 60rem) {
  .wrap {
    padding-inline: var(--space-md);
  }
  .hero,
  .split,
  .steps {
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-xl);
  }
  .hero {
    --scene-height: max(24rem, 60dvh);
    padding-block: var(--space-xl);
  }
  .hero.no-picture {
    padding-block: calc(var(--space-xl) * 2);
  }
  .steps {
    gap: var(--space-lg);
  }
  .band,
  section.split,
  .end {
    padding-block: calc(var(--space-xl) * 1.5);
  }
  h2 {
    font-size: 2rem;
  }
  .lead {
    font-size: var(--text-lg);
  }
  .pending {
    min-height: 12rem;
  }
  .try {
    width: 100%;
  }
}
</style>

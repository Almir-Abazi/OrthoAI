<script setup>
import { DISCLAIMER } from '../format.js'

const REPO = 'https://github.com/Almir-Abazi/OrthoAI'
</script>

<template>
  <footer class="foot">
    <div class="inner">
      <div class="about">
        <p class="name">OrthoAI</p>
        <p>Looks for broken bones in X-rays, and asks for a doctor when it is not sure.</p>
      </div>
      <nav aria-label="App">
        <h2>App</h2>
        <RouterLink class="quiet-link" to="/analyze">New analysis</RouterLink>
        <RouterLink class="quiet-link" to="/history">History</RouterLink>
      </nav>
      <nav aria-label="Project">
        <h2>Project</h2>
        <a class="quiet-link" :href="REPO">Source code</a>
        <a class="quiet-link" :href="`${REPO}/blob/main/docs/REPORT.md`">Technical report</a>
        <a class="quiet-link" :href="`${REPO}/releases`">Trained models</a>
      </nav>
      <nav aria-label="Data">
        <h2>Data</h2>
        <a class="quiet-link" href="https://doi.org/10.6084/m9.figshare.22363012">FracAtlas X-rays</a>
        <a class="quiet-link" href="https://www.nature.com/articles/s41597-023-02432-4">Abedeen et al., 2023</a>
        <a class="quiet-link" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
      </nav>
      <div class="legal">
        <p class="warning">{{ DISCLAIMER }}</p>
        <p>
          X-rays on this page were resized and cropped, and OrthoAI added the heatmap. The code is free software under
          <a :href="`${REPO}/blob/main/LICENSE`">AGPL-3.0</a>.
        </p>
      </div>
    </div>
  </footer>
</template>

<style scoped>
.foot {
  padding-block: calc(var(--space-xl) * 1.5) var(--space-xl);
  background: var(--color-accent);
  color: var(--color-viewer-ink);
}
.foot :focus-visible {
  outline-color: var(--color-review-band);
}
.inner {
  display: grid;
  grid-template-columns: minmax(0, 2fr) repeat(3, minmax(0, 1fr));
  gap: var(--space-xl);
  width: 100%;
  max-width: 78rem;
  margin-inline: auto;
  padding-inline: var(--space-xl);
}
.about {
  display: grid;
  gap: var(--space-sm);
  align-content: start;
}
.about p + p {
  max-width: 34ch;
}
.name {
  color: var(--color-accent-ink);
  font-family: var(--font-display);
  font-size: var(--text-2xl);
  font-weight: var(--display-weight);
  letter-spacing: var(--tracking-display);
  line-height: 1.2;
}
nav {
  display: grid;
  align-content: start;
  justify-items: start;
}
h2 {
  margin-bottom: var(--space-2xs);
  color: var(--color-viewer-ink);
  font-family: var(--font-body);
  font-size: var(--text-sm);
  font-weight: 500;
  letter-spacing: 0;
}
nav a {
  display: flex;
  align-items: center;
  min-height: 44px;
  color: var(--color-accent-ink);
  font-weight: 500;
}
.legal {
  display: grid;
  grid-column: 1 / -1;
  gap: var(--space-xs);
  padding-top: var(--space-lg);
  border-top: 1px solid var(--color-muted);
  font-size: var(--text-sm);
}
.legal p {
  max-width: 100ch;
}
.warning,
.legal a {
  color: var(--color-accent-ink);
}
@media (max-width: 60rem) {
  .foot {
    padding-block: var(--space-xl) var(--space-lg);
  }
  .inner {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-lg) var(--space-md);
    padding-inline: var(--space-md);
  }
  .about {
    grid-column: 1 / -1;
  }
}
</style>

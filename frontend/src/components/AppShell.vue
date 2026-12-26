<script setup>
import { DISCLAIMER } from '../format.js'
</script>

<template>
  <div class="shell">
    <header class="side">
      <RouterLink class="wordmark quiet-link" to="/" aria-label="OrthoAI, introduction">OrthoAI</RouterLink>
      <nav aria-label="Main">
        <RouterLink class="nav-link quiet-link" to="/analyze">New analysis</RouterLink>
        <RouterLink class="nav-link quiet-link" to="/history">History</RouterLink>
      </nav>
      <p class="disclaimer in-side">{{ DISCLAIMER }}</p>
    </header>
    <main class="main">
      <slot />
      <footer class="disclaimer in-page">{{ DISCLAIMER }}</footer>
    </main>
  </div>
</template>

<style scoped>
.shell {
  display: grid;
  grid-template-columns: 13.5rem minmax(0, 1fr);
  min-height: 100dvh;
}
.side {
  position: sticky;
  top: 0;
  display: flex;
  flex-direction: column;
  gap: var(--space-lg);
  height: 100dvh;
  padding: var(--space-lg) var(--space-md);
  background: var(--color-sidebar);
  border-right: 1px solid var(--color-border);
}
.wordmark {
  display: flex;
  align-items: center;
  min-height: 44px;
  padding-inline: var(--space-sm);
  font-family: var(--font-display);
  font-size: var(--text-xl);
  font-weight: var(--display-weight);
  letter-spacing: var(--tracking-display);
}
nav {
  display: grid;
  gap: var(--space-2xs);
}
.nav-link {
  display: flex;
  align-items: center;
  min-height: 44px;
  padding-inline: var(--space-sm);
  border-radius: var(--radius-button);
  color: var(--color-muted);
  font-weight: 500;
  white-space: nowrap;
}
.nav-link:active {
  color: var(--color-text);
}
.nav-link.router-link-exact-active {
  background: var(--color-accent-soft);
  color: var(--color-text);
}
@media (hover: hover) {
  .nav-link:hover {
    color: var(--color-text);
  }
}
.main {
  display: flex;
  flex-direction: column;
  gap: var(--space-md);
  width: 100%;
  max-width: 82rem;
  margin-inline: auto;
  padding: var(--space-md) var(--space-xl) var(--space-lg);
}
.disclaimer {
  margin-top: auto;
  padding-top: var(--space-md);
  border-top: 1px solid var(--color-border);
  color: var(--color-muted);
  font-size: var(--text-sm);
}
.in-side {
  padding-inline: var(--space-sm);
}
.in-page {
  display: none;
}
@media (max-width: 60rem) {
  .in-side {
    display: none;
  }
  .in-page {
    display: block;
  }
  .shell {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto 1fr;
  }
  .side {
    position: static;
    flex-direction: row;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-xs);
    height: auto;
    padding: var(--space-xs) var(--space-xs);
    border-right: 0;
    border-bottom: 1px solid var(--color-border);
  }
  nav {
    display: flex;
  }
  .wordmark {
    padding-inline: var(--space-xs);
  }
  .main {
    padding: var(--space-md);
  }
}
@media print {
  .side,
  .in-page {
    display: none;
  }
  .shell,
  .main {
    display: block;
    max-width: none;
    min-height: 0;
    padding: 0;
  }
}
</style>

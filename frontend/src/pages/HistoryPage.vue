<script setup>
import { computed, ref, watch } from 'vue'
import { useRoute } from 'vue-router'

import { fileUrl, getHistory } from '../api.js'
import VerdictTag from '../components/VerdictTag.vue'
import { dateTime, feedbackText, latestFeedback, percent } from '../format.js'

const PAGE_SIZE = 20

const route = useRoute()
const page = computed(() => Math.max(1, Number.parseInt(route.query.page, 10) || 1))
const reviewOnly = computed(() => route.query.show === 'review')

const data = ref(null)
const error = ref('')
let run = 0

const lastPage = computed(() => Math.max(1, Math.ceil((data.value?.total ?? 0) / PAGE_SIZE)))

const link = (changes) => {
  const query = { show: reviewOnly.value ? 'review' : undefined, page: page.value, ...changes }
  if (query.page === 1) query.page = undefined
  return { name: 'history', query }
}

async function load() {
  const mine = ++run
  error.value = ''
  data.value = null
  try {
    const answer = await getHistory({
      limit: PAGE_SIZE,
      offset: (page.value - 1) * PAGE_SIZE,
      needsReview: reviewOnly.value ? true : undefined,
    })
    if (mine === run) data.value = answer
  } catch (err) {
    if (mine === run) error.value = err.message
  }
}

watch([page, reviewOnly], load, { immediate: true })

const feedbackOf = (item) => {
  const latest = latestFeedback(item.feedback)
  return latest ? feedbackText(latest) : 'None yet'
}
</script>

<template>
  <div class="page-head">
    <h1>History</h1>
    <nav class="filters" aria-label="Filter">
      <RouterLink
        class="filter"
        :class="{ on: !reviewOnly }"
        :aria-current="!reviewOnly || undefined"
        :to="link({ show: undefined, page: 1 })"
      >
        All
      </RouterLink>
      <RouterLink
        class="filter"
        :class="{ on: reviewOnly }"
        :aria-current="reviewOnly || undefined"
        :to="link({ show: 'review', page: 1 })"
      >
        Needs doctor review
      </RouterLink>
    </nav>
  </div>

  <div v-if="error" class="notice notice-error" role="alert">
    <p>{{ error }}</p>
    <button type="button" class="btn" @click="load">Try again</button>
  </div>

  <div v-else-if="!data" class="panel skeleton" role="status" aria-label="Loading the history">
    <i v-for="n in 5" :key="n"></i>
  </div>

  <section v-else-if="!data.items.length" class="panel empty">
    <template v-if="reviewOnly">
      <h2>No case is waiting for a doctor</h2>
      <p>Images the model is not certain about are listed here.</p>
    </template>
    <template v-else-if="data.total">
      <h2>This page is empty</h2>
      <RouterLink class="btn" :to="link({ page: 1 })">Go to the newest</RouterLink>
    </template>
    <template v-else>
      <h2>No analysis yet</h2>
      <p>Every X-ray you analyze is saved here with its result.</p>
      <RouterLink class="btn btn-primary" to="/analyze">Analyze an X-ray</RouterLink>
    </template>
  </section>

  <template v-else>
    <section class="panel list">
      <table>
        <thead>
          <tr>
            <th scope="col">Image</th>
            <th scope="col">Result</th>
            <th scope="col" class="num">Chance of fracture</th>
            <th scope="col">Doctor feedback</th>
            <th scope="col">Analyzed</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in data.items" :key="item.id">
            <td class="image">
              <RouterLink :to="{ name: 'new', query: { analysis: item.id } }">
                <span class="thumb">
                  <img :src="fileUrl(item.image_url)" alt="" loading="lazy" @error="$event.target.hidden = true" />
                </span>
                <span class="name">{{ item.original_filename }}</span>
              </RouterLink>
            </td>
            <td>
              <VerdictTag :analysis="item" />
              <span v-if="!item.looks_like_xray" class="not-xray">Does not look like an X-ray</span>
            </td>
            <td class="num" data-label="Chance of fracture">{{ percent(item.probability) }}</td>
            <td data-label="Doctor feedback">{{ feedbackOf(item) }}</td>
            <td data-label="Analyzed">{{ dateTime(item.created_at) }}</td>
          </tr>
        </tbody>
      </table>
    </section>
    <nav v-if="lastPage > 1" class="pages" aria-label="Pages">
      <RouterLink v-if="page > 1" class="btn" :to="link({ page: page - 1 })">Newer</RouterLink>
      <span>Page {{ page }} of {{ lastPage }}</span>
      <RouterLink v-if="page < lastPage" class="btn" :to="link({ page: page + 1 })">Older</RouterLink>
    </nav>
  </template>
</template>

<style scoped>
.filters {
  display: flex;
  gap: var(--space-2xs);
}
.filter {
  display: inline-flex;
  align-items: center;
  min-height: 44px;
  padding-inline: var(--space-md);
  border-radius: var(--radius-control);
  color: var(--color-muted);
  font-weight: 600;
  text-decoration: none;
  white-space: nowrap;
}
.filter.on {
  background: var(--color-accent-soft);
  color: var(--color-text);
}
.list {
  padding-block: var(--space-xs);
}
table {
  width: 100%;
  border-collapse: collapse;
}
th {
  padding: var(--space-sm) var(--space-sm) var(--space-sm) 0;
  color: var(--color-muted);
  font-weight: 500;
  text-align: left;
  white-space: nowrap;
}
td {
  height: 56px;
  padding: var(--space-xs) var(--space-sm) var(--space-xs) 0;
  border-top: 1px solid var(--color-border);
}
.num {
  padding-right: var(--space-xl);
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.image {
  max-width: 18rem;
  overflow-wrap: anywhere;
  font-weight: 600;
}
.image a {
  display: flex;
  align-items: center;
  gap: var(--space-sm);
  text-decoration: none;
}
.name {
  min-width: 0;
  text-decoration: underline;
}
.thumb {
  flex: none;
  width: 48px;
  height: 48px;
  overflow: hidden;
  border-radius: 6px;
  background: var(--color-viewer);
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.not-xray {
  display: block;
  margin-top: var(--space-2xs);
  color: var(--color-fracture);
  font-weight: 600;
}
tbody tr {
  position: relative;
}
.image a::after {
  position: absolute;
  inset: 0;
  content: '';
}
@media (hover: hover) {
  tbody tr:hover {
    background: var(--color-panel-2);
  }
  .filter:hover {
    color: var(--color-text);
  }
}
.empty {
  display: grid;
  justify-items: start;
  gap: var(--space-sm);
}
.skeleton {
  display: grid;
  gap: var(--space-md);
}
.skeleton i {
  height: 40px;
  border-radius: var(--radius-control);
  background: var(--color-panel-2);
}
.pages {
  display: flex;
  align-items: center;
  gap: var(--space-md);
}
@media (max-width: 60rem) {
  thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip-path: inset(50%);
  }
  table,
  tbody,
  tr,
  td {
    display: block;
  }
  tr {
    padding-block: var(--space-sm);
    border-top: 1px solid var(--color-border);
  }
  tbody tr:first-child {
    border-top: 0;
  }
  td,
  td.num {
    height: auto;
    padding: var(--space-2xs) 0;
    border: 0;
    text-align: left;
  }
  .image {
    max-width: none;
  }
  td[data-label]::before {
    color: var(--color-muted);
    content: attr(data-label) ': ';
  }
}
</style>

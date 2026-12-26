<script setup>
import { computed, ref } from 'vue'

import { sendFeedback } from '../api.js'
import { dateTime, feedbackText, latestFeedback, VERDICTS } from '../format.js'

const props = defineProps({ analysis: { type: Object, required: true } })
const emit = defineEmits(['saved'])

const latest = computed(() => latestFeedback(props.analysis.feedback))
const editing = ref(false)
const correcting = ref(false)
const corrected = ref(null)
const note = ref('')
const sending = ref(false)
const error = ref('')

const options = computed(() =>
  Object.entries(VERDICTS)
    .filter(([id]) => id !== props.analysis.verdict)
    .map(([id, v]) => ({ id, label: v.answer })),
)

async function send(assessment) {
  sending.value = true
  error.value = ''
  try {
    const wrong = assessment === 'wrong'
    const saved = await sendFeedback({
      analysisId: props.analysis.id,
      assessment,
      correctedVerdict: wrong ? corrected.value : null,
      note: wrong ? note.value.trim() || null : null,
    })
    emit('saved', saved)
    editing.value = false
    correcting.value = false
    corrected.value = null
    note.value = ''
  } catch (err) {
    error.value = err.message
  } finally {
    sending.value = false
  }
}

function submitCorrection() {
  if (!corrected.value) {
    error.value = 'Choose what the image really shows.'
    return
  }
  send('wrong')
}
</script>

<template>
  <section class="panel feedback" aria-labelledby="feedback-title">
    <h2 id="feedback-title">Doctor feedback</h2>

    <template v-if="latest && !editing">
      <p role="status">
        <strong>{{ feedbackText(latest) }}</strong>
        <span class="muted"> on {{ dateTime(latest.created_at) }}</span>
      </p>
      <p v-if="latest.note" class="note">{{ latest.note }}</p>
      <button type="button" class="btn" @click="editing = true">Answer again</button>
    </template>

    <form v-else-if="correcting" class="form" @submit.prevent="submitCorrection">
      <fieldset>
        <legend>What does the image really show?</legend>
        <label v-for="o in options" :key="o.id" class="choice">
          <input v-model="corrected" type="radio" name="corrected" :value="o.id" />
          {{ o.label }}
        </label>
      </fieldset>
      <label class="field">
        Note (optional)
        <textarea v-model="note" name="note" rows="2" maxlength="2000"></textarea>
      </label>
      <div class="buttons">
        <button type="submit" class="btn" :disabled="sending">Save</button>
        <button type="button" class="btn" :disabled="sending" @click="correcting = false; error = ''">
          Cancel
        </button>
      </div>
    </form>

    <template v-else>
      <p>Is this result right?</p>
      <div class="buttons">
        <button type="button" class="btn" :disabled="sending" @click="send('correct')">Correct</button>
        <button type="button" class="btn" :disabled="sending" @click="correcting = true; error = ''">Wrong</button>
      </div>
    </template>

    <p v-if="error" class="error" role="alert">{{ error }}</p>
  </section>
</template>

<style scoped>
.feedback,
.form {
  display: grid;
  gap: var(--space-sm);
}
.feedback > .btn {
  justify-self: start;
}
.note {
  overflow-wrap: anywhere;
}
.buttons {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--space-xs);
}
fieldset {
  margin: 0;
  padding: 0;
  border: 0;
}
legend {
  padding: 0;
}
.choice {
  display: flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: 44px;
  cursor: pointer;
}
.choice input {
  width: 20px;
  height: 20px;
  margin: 0;
  accent-color: var(--color-accent);
}
.field {
  display: grid;
  gap: var(--space-2xs);
}
textarea {
  width: 100%;
  min-height: 4.5rem;
  padding: var(--space-xs) var(--space-sm);
  border: 1px solid var(--color-field-edge);
  border-radius: var(--radius-control);
  background: var(--color-panel);
  color: var(--color-text);
  resize: vertical;
}
.error {
  color: var(--color-fracture);
  font-weight: 600;
}
</style>

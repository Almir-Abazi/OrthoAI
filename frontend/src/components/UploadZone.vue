<script setup>
import { ref } from 'vue'

const emit = defineEmits(['file'])
const over = ref(false)

function onDrop(event) {
  over.value = false
  const file = event.dataTransfer.files[0]
  if (file) emit('file', file)
}
function onPick(event) {
  const file = event.target.files[0]
  event.target.value = ''
  if (file) emit('file', file)
}
</script>

<template>
  <label
    class="zone"
    :class="{ over }"
    @dragenter.prevent="over = true"
    @dragover.prevent="over = true"
    @dragleave="over = false"
    @drop.prevent="onDrop"
  >
    <input
      class="input"
      type="file"
      name="xray"
      accept="image/jpeg,image/png,.jpg,.jpeg,.png,.dcm,.dicom,application/dicom"
      @change="onPick"
    />
    <span class="btn btn-primary big">Choose an X-ray</span>
    <span class="hint">or drop the image here</span>
    <span class="muted">Only hands, legs, hips and shoulders: the model learned nothing else.</span>
    <span class="muted">JPG, PNG or DICOM, up to 10 MB</span>
    <span class="muted">DICOM headers (patient name, ID) are not stored: only the image is kept.</span>
  </label>
</template>

<style scoped>
.zone {
  display: grid;
  place-content: center;
  justify-items: center;
  gap: var(--space-sm);
  min-height: min(32rem, 62dvh);
  padding: var(--space-lg);
  border: 2px dashed var(--color-field-edge);
  border-radius: var(--radius-panel);
  background: var(--color-panel);
  text-align: center;
  cursor: pointer;
}
.zone.over {
  border-color: var(--color-accent);
  background: var(--color-accent-soft);
}
.zone:has(.input:focus-visible) {
  outline: 2px solid var(--color-focus);
  outline-offset: 2px;
}
.input {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
}
.big {
  min-height: 56px;
  border-radius: var(--radius-button-big);
  font-size: var(--text-lg);
}
.hint {
  font-size: var(--text-lg);
}
</style>

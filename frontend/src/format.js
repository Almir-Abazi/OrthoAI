export const VERDICTS = {
  fracture: {
    label: 'Possible fracture',
    answer: 'Fracture',
    tone: 'fracture',
    explain: 'The model finds signs of a fracture in this image.',
  },
  no_fracture: {
    label: 'No fracture found',
    answer: 'No fracture',
    tone: 'clear',
    explain: 'The model finds no clear sign of a fracture. It can still miss one.',
  },
  needs_review: {
    label: 'Needs doctor review',
    answer: 'Unclear, needs another look',
    tone: 'review',
    explain: 'The model is not certain enough to decide. A doctor should read this image.',
  },
}

const PROVISIONAL = {
  label: 'Test model only',
  tone: 'review',
  explain: 'This answer comes from an unfinished test model. Do not read it as a result.',
}

export function verdictOf(analysis) {
  if (analysis.provisional_model) return PROVISIONAL
  const verdict = VERDICTS[analysis.verdict]
  if (analysis.looks_like_xray) return verdict
  return { ...verdict, tone: 'plain', explain: 'Do not trust this answer: the picture does not look like an X-ray.' }
}

export const detectionsOf = (analysis) => (analysis.detector_checkpoint ? analysis.detections : null)

export function detectionText(analysis) {
  const boxes = detectionsOf(analysis)
  if (!boxes) return 'Detection: not available'
  if (!boxes.length) return 'Detection: no area marked'
  return `Detection: ${boxes.length} ${boxes.length === 1 ? 'area' : 'areas'} marked`
}

export function detectionReport(analysis) {
  const boxes = detectionsOf(analysis)
  if (!boxes) return 'Not available. No detection model has checked this image.'
  if (!boxes.length) return 'No area marked. This does not rule out a fracture.'
  const sure = boxes.map((b) => percent(b.confidence)).join(', ')
  return `${boxes.length} ${boxes.length === 1 ? 'area' : 'areas'} marked (confidence ${sure}).`
}

export const hasReviewBand = (lo, hi) => hi - lo >= 0.01

export function reviewRule(lo, hi) {
  if (!hasReviewBand(lo, hi)) return `The model says fracture above ${percent(hi)}.`
  if (lo <= 0 && hi >= 1) return 'With the current settings a doctor decides every case.'
  return `Between ${percent(lo)} and ${percent(hi)} a doctor decides.`
}

export function reviewReport({ review_lo: lo, review_hi: hi }) {
  const rule = reviewRule(lo, hi)
  if (!hasReviewBand(lo, hi) || (lo <= 0 && hi >= 1)) return rule
  return `${rule} Below that the model answers no fracture, above it fracture.`
}

const hasDicomName = (name) => /\.(dcm|dicom)$/i.test(name)

export async function isDicom(file) {
  if (hasDicomName(file.name)) return true
  return (await file.slice(128, 132).text().catch(() => '')) === 'DICM'
}

export const originalCaption = (analysis) =>
  hasDicomName(analysis.original_filename) ? 'The image converted from the DICOM file.' : 'The image as it was uploaded.'

export function percent(p) {
  if (p > 0 && p < 0.01) return '<1%'
  if (p < 1 && p > 0.99) return '>99%'
  return `${Math.round(p * 100)}%`
}

export const dateTime = (iso) =>
  new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(iso))

export function feedbackText(feedback) {
  if (feedback.assessment === 'correct') return 'Marked correct'
  const really = VERDICTS[feedback.corrected_verdict]
  return really ? `Marked wrong: ${really.answer.toLowerCase()}` : 'Marked wrong'
}

export const latestFeedback = (list) =>
  [...list].sort((a, b) => a.created_at.localeCompare(b.created_at)).at(-1) ?? null

export const DISCLAIMER =
  'Research prototype for decision support. The output is not a medical diagnosis and must be reviewed by a qualified health professional.'

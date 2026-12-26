export const VERDICTS = {
  fracture: {
    label: 'Fracture likely',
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

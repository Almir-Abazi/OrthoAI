const BASE = '/api'
const TIMEOUT_MS = 60_000

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function messageFrom(body, status) {
  const detail = body?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail) && detail.length) return detail.map((d) => d.msg).join('; ')
  if (status === 413) return 'The file is too large. The limit is 10 MB.'
  if (status >= 502) return 'The analysis service is not reachable. Check that the API is running.'
  return `The request failed (${status}).`
}

async function request(path, options) {
  let res
  try {
    res = await fetch(BASE + path, { ...options, signal: AbortSignal.timeout(TIMEOUT_MS) })
  } catch (err) {
    if (err.name === 'TimeoutError') {
      throw new ApiError('The analysis service took too long to answer.', 0)
    }
    throw new ApiError('The analysis service is not reachable. Check that the API is running.', 0)
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) throw new ApiError(messageFrom(body, res.status), res.status)
  return body
}

function postJson(path, data) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export const getHealth = () => request('/health')

export function uploadImage(file) {
  const form = new FormData()
  form.append('file', file)
  return request('/upload', { method: 'POST', body: form })
}

export const analyze = (uploadId) => postJson('/analyze', { upload_id: uploadId })

export const getAnalysis = (id) => request(`/analyses/${encodeURIComponent(id)}`)

export function getHistory({ limit = 20, offset = 0, needsReview } = {}) {
  const query = new URLSearchParams({ limit, offset })
  if (needsReview !== undefined) query.set('needs_review', needsReview)
  return request(`/history?${query}`)
}

export const sendFeedback = ({ analysisId, assessment, correctedVerdict = null, note = null }) =>
  postJson('/feedback', {
    analysis_id: analysisId,
    assessment,
    corrected_verdict: correctedVerdict,
    note,
  })

export const fileUrl = (path) => (path ? BASE + path : null)

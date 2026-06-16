import axios from 'axios'

const api = axios.create({ baseURL: '/api' })

api.interceptors.request.use(config => {
  const token = localStorage.getItem('hw_token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

api.interceptors.response.use(
  res => res,
  err => {
    if (err.response?.status === 401) {
      localStorage.removeItem('hw_token')
      window.location.href = '/login'
    }
    return Promise.reject(err)
  }
)

// ── Auth ──────────────────────────────────────────────────────────────────────
export const authAPI = {
  register: (data: { name: string; email: string; password: string; preferred_language?: string }) =>
    api.post('/auth/register', data),
  login: (data: { email: string; password: string }) =>
    api.post('/auth/login', data),
  me: () => api.get('/auth/me'),
  updateMe: (data: object) => api.put('/auth/me', data),
}

// ── Sessions ──────────────────────────────────────────────────────────────────
export const sessionsAPI = {
  create: (data: { health_type: string; language: string }) =>
    api.post('/sessions', data),
  list: () => api.get('/sessions'),
  get: (id: number) => api.get(`/sessions/${id}`),
}

// ── Analysis ──────────────────────────────────────────────────────────────────
export const analysisAPI = {
  run: (data: { session_id: number; input_type: string; content: string; health_type: string; language: string }) =>
    api.post('/analysis', data),
  runImage: (formData: FormData) =>
    api.post('/analysis/image', formData, { headers: { 'Content-Type': 'multipart/form-data' } }),
  get: (id: number) => api.get(`/analysis/${id}`),
}

// ── Emergency ─────────────────────────────────────────────────────────────────
export const emergencyAPI = {
  services: (type: string, q = '') => api.get(`/emergency/services?type=${type}&q=${q}`),
  hotlines: () => api.get('/emergency/hotlines'),
  log: (data: object) => api.post('/emergency/log', data),
}

// ── Reports ───────────────────────────────────────────────────────────────────
export const reportsAPI = {
  generate: (data: { session_id: number; analysis_id: number }) =>
    api.post('/reports', data),
  list: () => api.get('/reports'),
  downloadUrl: (id: number) => `/api/reports/${id}/download`,
}

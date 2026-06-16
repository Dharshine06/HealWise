export interface User {
  id: number
  name: string
  email: string
  preferred_language: string
  created_at: string
}

export interface AuthResponse {
  access_token: string
  token_type: string
  user: User
}

export interface Session {
  id: number
  health_type: 'mental' | 'physical'
  language: string
  created_at: string
}

export interface Analysis {
  id: number
  session_id: number
  input_type: 'text' | 'voice' | 'image'
  condition: string
  confidence: number
  severity: 'mild' | 'moderate' | 'severe'
  description: string
  symptoms: string[]
  recommendations: string[]
  home_remedies: string[]
  diet_suggestions: string[]
  feature_importance: Record<string, number>
  warning: string | null
  gad7_score: number | null
  phq_score: number | null
  created_at: string
}

export interface Service {
  id: number
  name: string
  type: string
  distance: string
  rating: number
  address: string
  phone: string
  open_now: boolean
  emergency: boolean
  specialties: string[]
}

export interface HistoryItem {
  session_id: number
  health_type: string
  language: string
  condition: string | null
  severity: string | null
  created_at: string
}

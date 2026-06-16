import { useState, useEffect } from 'react'
import { authAPI } from '../api'
import type { User } from '../types'

export function useAuth() {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const token = localStorage.getItem('hw_token')
    if (token) {
      authAPI.me()
        .then(res => setUser(res.data))
        .catch(() => localStorage.removeItem('hw_token'))
        .finally(() => setLoading(false))
    } else {
      setLoading(false)
    }
  }, [])

  const login = async (email: string, password: string) => {
    const res = await authAPI.login({ email, password })
    localStorage.setItem('hw_token', res.data.access_token)
    setUser(res.data.user)
    return res.data
  }

  const register = async (name: string, email: string, password: string, lang = 'en') => {
    const res = await authAPI.register({ name, email, password, preferred_language: lang })
    localStorage.setItem('hw_token', res.data.access_token)
    setUser(res.data.user)
    return res.data
  }

  const logout = () => {
    localStorage.removeItem('hw_token')
    setUser(null)
  }

  return { user, loading, login, register, logout }
}

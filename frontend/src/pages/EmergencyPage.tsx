import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { emergencyAPI } from '../api'
import type { Service } from '../types'

type ServiceTab = 'hospitals' | 'clinics' | 'mental' | 'ayurveda' | 'pharmacy'

const TABS: { key: ServiceTab; label: string }[] = [
  { key: 'hospitals', label: '🏥 Hospitals' },
  { key: 'clinics', label: '🏠 Clinics' },
  { key: 'mental', label: '🧠 Mental Health' },
  { key: 'ayurveda', label: '🌿 Ayurveda' },
  { key: 'pharmacy', label: '💊 Pharmacy' },
]

export default function EmergencyPage() {
  const navigate = useNavigate()
  const [activeTab, setActiveTab] = useState<ServiceTab>('hospitals')
  const [services, setServices] = useState<Service[]>([])
  const [loading, setLoading] = useState(false)
  const [hotlines, setHotlines] = useState<{ number: string; label: string }[]>([])

  useEffect(() => {
    emergencyAPI.hotlines().then(r => setHotlines(r.data.hotlines)).catch(() => {})
  }, [])

  useEffect(() => {
    setLoading(true)
    emergencyAPI.services(activeTab).then(r => setServices(r.data.services)).catch(() => setServices([])).finally(() => setLoading(false))
  }, [activeTab])

  return (
    <div className="min-h-screen py-8 px-4">
      <div className="max-w-3xl mx-auto space-y-4">

        {/* Header */}
        <div className="bg-white rounded-2xl shadow-lg p-5">
          <div className="flex items-center justify-between">
            <button onClick={() => navigate(-1)} className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50 text-gray-600">← Back</button>
            <h2 className="text-lg font-bold text-gray-800">🚨 Emergency & Healthcare Services</h2>
            <div />
          </div>
        </div>

        {/* Hotlines */}
        <div className="bg-white rounded-2xl shadow-lg p-6">
          <h3 className="font-bold text-red-600 mb-4">🆘 Emergency Hotlines</h3>
          <div className="space-y-2">
            {hotlines.map(h => (
              <div key={h.number} className="flex items-center justify-between bg-red-50 rounded-xl px-4 py-3">
                <div>
                  <p className="text-xl font-bold text-red-700">{h.number}</p>
                  <p className="text-sm text-red-500">{h.label}</p>
                </div>
                <a href={`tel:${h.number.replace(/-/g, '')}`}
                  className={`px-4 py-2 rounded-lg text-white text-sm font-semibold ${h.number === '108' || h.number === '102' ? 'bg-red-500' : 'bg-purple-500'}`}>
                  📞 Call
                </a>
              </div>
            ))}
          </div>
        </div>

        {/* Services */}
        <div className="bg-white rounded-2xl shadow-lg p-6">
          {/* Tab bar */}
          <div className="flex flex-wrap gap-1 bg-gray-100 p-1 rounded-xl mb-5">
            {TABS.map(tab => (
              <button key={tab.key} onClick={() => setActiveTab(tab.key)}
                className={`flex-1 px-2 py-2 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${activeTab === tab.key ? 'bg-white text-gray-800 shadow-sm' : 'text-gray-500'}`}>
                {tab.label}
              </button>
            ))}
          </div>

          {loading ? (
            <div className="text-center py-8">
              <div className="inline-block w-8 h-8 border-4 border-blue-200 border-t-blue-500 rounded-full animate-spin"></div>
            </div>
          ) : (
            <div className="space-y-3">
              {services.map(s => (
                <div key={s.id} className="border border-gray-200 rounded-xl p-4 hover:border-blue-300 transition-all">
                  <div className="flex items-start justify-between mb-2">
                    <div>
                      <h3 className="font-semibold text-gray-800">{s.name}</h3>
                      <p className="text-gray-400 text-xs">{s.type}</p>
                    </div>
                    <div className="flex items-center gap-2 flex-shrink-0">
                      <span className="text-amber-500 text-sm">★ {s.rating}</span>
                      {s.emergency && <span className="px-2 py-0.5 bg-red-100 text-red-600 text-xs rounded-full font-semibold">Emergency</span>}
                    </div>
                  </div>
                  <div className="flex items-center gap-3 text-xs text-gray-400 mb-2">
                    <span>📍 {s.distance}</span>
                    <span className={`px-2 py-0.5 rounded-full font-semibold ${s.open_now ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-600'}`}>
                      {s.open_now ? '● Open Now' : '● Closed'}
                    </span>
                  </div>
                  <p className="text-gray-400 text-xs mb-3">🏠 {s.address}</p>
                  <div className="flex flex-wrap gap-1 mb-3">
                    {s.specialties.map(sp => (
                      <span key={sp} className="px-2 py-0.5 bg-gray-100 text-gray-500 text-xs rounded-full">{sp}</span>
                    ))}
                  </div>
                  <div className="flex gap-2">
                    <a href={`https://www.google.com/maps/search/${encodeURIComponent(s.name + ' ' + s.address)}`}
                      target="_blank" rel="noreferrer"
                      className="flex-1 py-2 bg-blue-500 text-white text-sm font-semibold rounded-lg text-center">📍 Get Directions</a>
                    <a href={`tel:${s.phone.replace(/\s/g, '')}`}
                      className="px-4 py-2 border border-gray-300 text-gray-600 text-sm rounded-lg">📞 Call</a>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

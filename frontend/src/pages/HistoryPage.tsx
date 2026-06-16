import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { sessionsAPI } from '../api'
import type { HistoryItem } from '../types'

const SEV_BADGE: Record<string, string> = {
  mild: 'bg-green-100 text-green-700',
  moderate: 'bg-yellow-100 text-yellow-700',
  severe: 'bg-red-100 text-red-700',
}

export default function HistoryPage() {
  const navigate = useNavigate()
  const [sessions, setSessions] = useState<HistoryItem[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    sessionsAPI.list()
      .then(r => setSessions(r.data))
      .catch(() => setSessions([]))
      .finally(() => setLoading(false))
  }, [])

  return (
    <div className="min-h-screen py-8 px-4">
      <div className="max-w-2xl mx-auto">
        <div className="bg-white rounded-2xl shadow-lg p-5 mb-4">
          <div className="flex items-center justify-between">
            <button onClick={() => navigate('/health-type')} className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50 text-gray-600">← Back</button>
            <h2 className="text-lg font-bold text-gray-800">📋 Past Sessions</h2>
            <div />
          </div>
        </div>

        {loading ? (
          <div className="text-center py-16">
            <div className="inline-block w-8 h-8 border-4 border-blue-200 border-t-blue-500 rounded-full animate-spin"></div>
          </div>
        ) : sessions.length === 0 ? (
          <div className="bg-white rounded-2xl shadow-lg p-10 text-center">
            <div className="text-5xl mb-4">📋</div>
            <h3 className="font-semibold text-gray-700 mb-2">No past sessions</h3>
            <p className="text-gray-400 text-sm mb-6">Your health analysis history will appear here</p>
            <button onClick={() => navigate('/health-type')} className="px-6 py-2.5 bg-blue-500 text-white font-semibold rounded-xl">Start Analysis</button>
          </div>
        ) : (
          <div className="space-y-3">
            {sessions.map(s => (
              <div key={s.session_id} className="bg-white rounded-2xl shadow-sm p-5 border border-gray-100">
                <div className="flex items-center justify-between mb-2">
                  <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${s.health_type === 'mental' ? 'bg-purple-100 text-purple-700' : 'bg-green-100 text-green-700'}`}>
                    {s.health_type === 'mental' ? '🧠 Mental' : '🩺 Physical'}
                  </span>
                  <span className="text-gray-400 text-xs">
                    {new Date(s.created_at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })}
                  </span>
                </div>
                <h3 className="font-semibold text-gray-800 mb-2">{s.condition || 'Health Analysis'}</h3>
                {s.severity && (
                  <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold uppercase ${SEV_BADGE[s.severity] || SEV_BADGE.mild}`}>
                    {s.severity}
                  </span>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

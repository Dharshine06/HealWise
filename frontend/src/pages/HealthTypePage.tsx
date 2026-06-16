import { useNavigate } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

export default function HealthTypePage() {
  const navigate = useNavigate()
  const { user, logout } = useAuth()

  const select = (type: 'mental' | 'physical') => {
    sessionStorage.setItem('hw_health_type', type)
    navigate('/input')
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-lg p-8 w-full max-w-2xl">
        {/* Top bar */}
        <div className="flex items-center justify-between mb-8">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center text-base">🏥</div>
            <span className="font-extrabold text-lg bg-gradient-to-r from-blue-500 to-purple-600 bg-clip-text text-transparent">HealWise</span>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-sm text-gray-500">{user?.name}</span>
            <button onClick={() => { logout(); navigate('/login') }}
              className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50 text-gray-600">
              Sign Out
            </button>
          </div>
        </div>

        <div className="text-center mb-8">
          <h1 className="text-2xl font-bold text-gray-800">How can HealWise help you?</h1>
          <p className="text-gray-500 mt-1">Choose the type of health concern</p>
        </div>

        <div className="grid grid-cols-2 gap-6">
          {/* Mental Health */}
          <button onClick={() => select('mental')}
            className="border-2 border-gray-200 rounded-2xl p-7 text-center cursor-pointer hover:border-purple-400 hover:bg-purple-50 transition-all group">
            <div className="w-16 h-16 rounded-full bg-purple-100 flex items-center justify-center text-3xl mx-auto mb-4">🧠</div>
            <h3 className="font-semibold text-purple-800 text-lg mb-2">Mental Health</h3>
            <p className="text-sm text-gray-500">Stress, anxiety, depression, sleep issues, emotional well-being</p>
            <div className="mt-4 px-4 py-2 bg-purple-100 text-purple-700 border border-purple-300 rounded-lg font-semibold text-sm">
              Select Mental Health
            </div>
          </button>

          {/* Physical Health */}
          <button onClick={() => select('physical')}
            className="border-2 border-gray-200 rounded-2xl p-7 text-center cursor-pointer hover:border-green-400 hover:bg-green-50 transition-all group">
            <div className="w-16 h-16 rounded-full bg-green-100 flex items-center justify-center text-3xl mx-auto mb-4">🩺</div>
            <h3 className="font-semibold text-green-800 text-lg mb-2">Physical Health</h3>
            <p className="text-sm text-gray-500">Symptoms, pain, injuries, medications, physical concerns</p>
            <div className="mt-4 px-4 py-2 bg-green-100 text-green-700 border border-green-300 rounded-lg font-semibold text-sm">
              Select Physical Health
            </div>
          </button>
        </div>

        <div className="mt-6 bg-amber-50 border-l-4 border-amber-400 px-4 py-3 rounded text-sm text-amber-800">
          <strong>⚠️ Disclaimer:</strong> HealWise provides AI-based informational support only. It is NOT a substitute for professional medical diagnosis. In emergencies call <strong>108</strong>.
        </div>

        <div className="mt-4 text-center">
          <button onClick={() => navigate('/history')} className="text-blue-500 underline text-sm">
            📋 View Past Sessions
          </button>
          <span className="mx-3 text-gray-300">|</span>
          <button onClick={() => navigate('/emergency')} className="text-red-500 underline text-sm">
            🚨 Emergency Services
          </button>
        </div>
      </div>
    </div>
  )
}

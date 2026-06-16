import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { reportsAPI } from '../api'
import type { Analysis } from '../types'

type Tab = 'symptoms' | 'recommendations' | 'remedies' | 'diet' | 'shap' | 'scores'

const SEV_BADGE: Record<string, string> = {
  mild: 'bg-green-100 text-green-800',
  moderate: 'bg-yellow-100 text-yellow-800',
  severe: 'bg-red-100 text-red-800',
}

export default function AnalysisPage() {
  const navigate = useNavigate()
  const [activeTab, setActiveTab] = useState<Tab>('symptoms')
  const [reportLoading, setReportLoading] = useState(false)

  const raw = sessionStorage.getItem('hw_analysis')
  const result: Analysis | null = raw ? JSON.parse(raw) : null

  if (!result) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <p className="text-gray-500 mb-4">No analysis found.</p>
          <button onClick={() => navigate('/input')} className="px-6 py-2 bg-blue-500 text-white rounded-lg">Go Back</button>
        </div>
      </div>
    )
  }

  const downloadReport = async () => {
    setReportLoading(true)
    try {
      const sessionId = Number(sessionStorage.getItem('hw_session_id'))
      const analysisId = Number(sessionStorage.getItem('hw_analysis_id'))
      const res = await reportsAPI.generate({ session_id: sessionId, analysis_id: analysisId })
      window.open(reportsAPI.downloadUrl(res.data.id), '_blank')
    } catch {
      alert('Report generation failed. Please try again.')
    } finally {
      setReportLoading(false)
    }
  }

  const TABS: { key: Tab; label: string }[] = [
    { key: 'symptoms', label: '🔍 Symptoms' },
    { key: 'recommendations', label: '💡 Recommendations' },
    { key: 'remedies', label: '🌿 Remedies' },
    { key: 'diet', label: '🥗 Diet' },
    { key: 'shap', label: '📊 AI Explanation' },
    ...(result.gad7_score !== null || result.phq_score !== null ? [{ key: 'scores' as Tab, label: '📋 Scores' }] : []),
  ]

  return (
    <div className="min-h-screen py-8 px-4">
      <div className="max-w-3xl mx-auto space-y-4">

        {/* Header card */}
        <div className="bg-white rounded-2xl shadow-lg p-6">
          <div className="flex items-center justify-between mb-4">
            <button onClick={() => navigate('/input')} className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50 text-gray-600">← New Analysis</button>
            <div className="flex gap-2">
              <button onClick={() => navigate('/emergency')} className="px-3 py-1.5 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50">🚨 Emergency</button>
              <button onClick={downloadReport} disabled={reportLoading}
                className="px-3 py-1.5 text-sm bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50">
                {reportLoading ? '…' : '⬇ Report'}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-4 mb-4">
            <div className="text-4xl">{result.input_type === 'image' ? '📷' : sessionStorage.getItem('hw_health_type') === 'mental' ? '🧠' : '🩺'}</div>
            <div>
              <h2 className="text-xl font-bold text-gray-800 mb-1">{result.condition}</h2>
              <div className="flex items-center gap-2">
                <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold uppercase ${SEV_BADGE[result.severity] || SEV_BADGE.mild}`}>
                  {result.severity}
                </span>
                <span className="text-gray-400 text-sm">Confidence: {result.confidence}%</span>
              </div>
            </div>
          </div>

          <div className="w-full h-2 bg-gray-100 rounded-full overflow-hidden mb-4">
            <div className="h-full bg-gradient-to-r from-blue-400 to-purple-500 rounded-full transition-all"
              style={{ width: `${result.confidence}%` }} />
          </div>
          <p className="text-gray-600 text-sm leading-relaxed">{result.description}</p>
        </div>

        {/* Emergency alert */}
        {(result.warning || result.severity === 'severe') && (
          <div className="bg-red-50 border-l-4 border-red-500 rounded-xl p-4">
            <p className="text-red-800 font-semibold mb-2">⚠️ {result.warning || 'Your symptoms may require immediate medical attention.'}</p>
            <div className="flex gap-2">
              <button onClick={() => navigate('/emergency')} className="px-4 py-1.5 bg-red-500 text-white text-sm rounded-lg font-semibold">📍 Find Emergency Services</button>
              <a href="tel:108" className="px-4 py-1.5 border border-red-400 text-red-600 text-sm rounded-lg font-semibold">📞 Call 108</a>
            </div>
          </div>
        )}

        {/* Tabs card */}
        <div className="bg-white rounded-2xl shadow-lg p-6">
          {/* Tab bar */}
          <div className="flex flex-wrap gap-1 bg-gray-100 p-1 rounded-xl mb-6">
            {TABS.map(tab => (
              <button key={tab.key} onClick={() => setActiveTab(tab.key)}
                className={`flex-1 px-3 py-2 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${activeTab === tab.key ? 'bg-white text-gray-800 shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
                {tab.label}
              </button>
            ))}
          </div>

          {/* Symptoms */}
          {activeTab === 'symptoms' && (
            <div className="flex flex-wrap gap-2">
              {result.symptoms.length ? result.symptoms.map((s, i) => (
                <span key={i} className="px-3 py-1.5 bg-blue-50 border border-blue-200 text-blue-700 rounded-full text-sm font-medium">✓ {s}</span>
              )) : <p className="text-gray-400">No symptoms identified.</p>}
            </div>
          )}

          {/* Recommendations */}
          {activeTab === 'recommendations' && (
            <div className="space-y-3">
              {result.recommendations.map((rec, i) => (
                <div key={i} className="flex gap-3 p-3 bg-gray-50 rounded-xl">
                  <div className="w-2 h-2 rounded-full bg-blue-500 mt-1.5 flex-shrink-0" />
                  <div>
                    <p className="text-xs font-semibold text-blue-500 mb-0.5">Step {i + 1}</p>
                    <p className="text-sm text-gray-700">{rec}</p>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Remedies */}
          {activeTab === 'remedies' && (
            <div className="space-y-3">
              <p className="text-gray-400 text-sm mb-4">Traditional, Ayurvedic, and home-based remedies</p>
              {result.home_remedies.map((rem, i) => (
                <div key={i} className="flex gap-3 p-3 bg-green-50 rounded-xl">
                  <div className="w-2 h-2 rounded-full bg-green-500 mt-1.5 flex-shrink-0" />
                  <div>
                    <p className="text-xs font-semibold text-green-600 mb-0.5">Remedy {i + 1}</p>
                    <p className="text-sm text-gray-700">{rem}</p>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Diet */}
          {activeTab === 'diet' && (
            <div className="space-y-2">
              {result.diet_suggestions.map((d, i) => (
                <div key={i} className="flex gap-3 p-3 bg-amber-50 border-l-4 border-amber-400 rounded-r-xl text-sm text-gray-700">
                  🥗 {d}
                </div>
              ))}
            </div>
          )}

          {/* SHAP */}
          {activeTab === 'shap' && (
            <div>
              <h3 className="font-semibold text-gray-800 mb-1">Key Contributing Factors</h3>
              <p className="text-gray-400 text-sm mb-5">SHAP-style feature importance — which factors most influenced this analysis</p>
              <div className="space-y-3">
                {Object.entries(result.feature_importance).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                  <div key={k} className="flex items-center gap-3">
                    <span className="text-sm text-gray-500 w-44 flex-shrink-0 capitalize">{k.replace(/_/g, ' ')}</span>
                    <div className="flex-1 h-2.5 bg-gray-100 rounded-full overflow-hidden">
                      <div className="h-full bg-gradient-to-r from-blue-400 to-purple-500 rounded-full"
                        style={{ width: `${Math.round(v * 100)}%` }} />
                    </div>
                    <span className="text-xs font-semibold text-gray-400 w-9 text-right">{Math.round(v * 100)}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Scores */}
          {activeTab === 'scores' && (
            <div>
              <div className="grid grid-cols-2 gap-4 mb-4">
                {result.gad7_score !== null && (
                  <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 text-center">
                    <p className="text-xs text-gray-400 mb-1">GAD-7 Score</p>
                    <p className="text-4xl font-bold text-purple-500">{result.gad7_score}</p>
                    <p className="text-xs text-gray-400 mt-1">/ 21 — {result.gad7_score <= 4 ? 'Minimal' : result.gad7_score <= 9 ? 'Mild' : result.gad7_score <= 14 ? 'Moderate' : 'Severe'} Anxiety</p>
                  </div>
                )}
                {result.phq_score !== null && (
                  <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 text-center">
                    <p className="text-xs text-gray-400 mb-1">PHQ-9 Score</p>
                    <p className="text-4xl font-bold text-blue-500">{result.phq_score}</p>
                    <p className="text-xs text-gray-400 mt-1">/ 27 — {result.phq_score <= 4 ? 'Minimal' : result.phq_score <= 9 ? 'Mild' : result.phq_score <= 14 ? 'Moderate' : 'Severe'} Depression</p>
                  </div>
                )}
              </div>
              <div className="bg-blue-50 border-l-4 border-blue-400 px-4 py-3 rounded text-sm text-blue-800">
                These are AI-estimated scores, not a clinical assessment. Please consult a mental health professional for formal evaluation.
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { sessionsAPI, analysisAPI } from '../api'

type Method = 'text' | 'voice' | 'image'

export default function InputPage() {
  const navigate = useNavigate()
  const healthType = sessionStorage.getItem('hw_health_type') || 'physical'
  const language = sessionStorage.getItem('hw_lang') || 'en'

  const [method, setMethod] = useState<Method>('text')
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Voice
  const [voiceState, setVoiceState] = useState<'idle' | 'recording' | 'done'>('idle')
  const [voiceSeconds, setVoiceSeconds] = useState(0)
  const [voiceTranscript, setVoiceTranscript] = useState('')
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const recognitionRef = useRef<any>(null)

  // Image
  const [imageFile, setImageFile] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState('')
  const [imgDesc, setImgDesc] = useState('')

  const isMental = healthType === 'mental'

  const runAnalysis = async (inputType: string, content: string, file?: File) => {
    setLoading(true); setError('')
    try {
      // 1. Create session
      const sessionRes = await sessionsAPI.create({ health_type: healthType, language })
      const sessionId = sessionRes.data.id
      sessionStorage.setItem('hw_session_id', String(sessionId))

      let analysisData
      if (inputType === 'image' && file) {
        const form = new FormData()
        form.append('session_id', String(sessionId))
        form.append('health_type', healthType)
        form.append('language', language)
        form.append('description', content)
        form.append('file', file)
        const res = await analysisAPI.runImage(form)
        analysisData = res.data
      } else {
        const res = await analysisAPI.run({ session_id: sessionId, input_type: inputType, content, health_type: healthType, language })
        analysisData = res.data
      }

      sessionStorage.setItem('hw_analysis', JSON.stringify(analysisData))
      sessionStorage.setItem('hw_analysis_id', String(analysisData.id))
      navigate('/analysis')
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Analysis failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  // Voice helpers
  const startVoice = () => {
    setVoiceTranscript(''); setVoiceSeconds(0)
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (SR) {
      const rec = new SR()
      rec.lang = language === 'hi' ? 'hi-IN' : language === 'ta' ? 'ta-IN' : 'en-IN'
      rec.continuous = true; rec.interimResults = false
      rec.onresult = (e: any) => setVoiceTranscript(Array.from(e.results as any[]).map((r: any) => r[0].transcript).join(' '))
      rec.start(); recognitionRef.current = rec
    }
    setVoiceState('recording')
    timerRef.current = setInterval(() => setVoiceSeconds(s => s + 1), 1000)
  }

  const stopVoice = () => {
    if (timerRef.current) clearInterval(timerRef.current)
    if (recognitionRef.current) { try { recognitionRef.current.stop() } catch {} }
    setVoiceState('done')
    if (!voiceTranscript) setVoiceTranscript(`Voice input (${voiceSeconds}s): Patient described ${healthType} concern via voice.`)
  }

  const handleImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setImageFile(file)
    const reader = new FileReader()
    reader.onload = ev => setImagePreview(ev.target?.result as string)
    reader.readAsDataURL(file)
  }

  const fmt = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

  const badge = isMental
    ? <span className="px-3 py-1 bg-purple-100 text-purple-700 rounded-full text-sm font-semibold">🧠 Mental Health</span>
    : <span className="px-3 py-1 bg-green-100 text-green-700 rounded-full text-sm font-semibold">🩺 Physical Health</span>

  return (
    <div className="min-h-screen py-8 px-4">
      <div className="max-w-2xl mx-auto">
        <div className="bg-white rounded-2xl shadow-lg p-7">
          {/* Header */}
          <div className="flex items-center justify-between mb-6">
            <button onClick={() => navigate('/health-type')}
              className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50 text-gray-600">← Back</button>
            {badge}
          </div>

          <h2 className="text-xl font-bold text-gray-800 mb-1">Describe Your Concern</h2>
          <p className="text-gray-500 text-sm mb-6">Share symptoms using text, voice, or image. AI will analyse and give personalised recommendations.</p>

          {/* Method selector */}
          <div className="grid grid-cols-3 gap-3 mb-6">
            {(['text', 'voice', 'image'] as Method[]).map(m => (
              <button key={m} onClick={() => setMethod(m)}
                className={`border-2 rounded-xl p-4 text-center transition-all ${method === m ? 'border-blue-400 bg-blue-50' : 'border-gray-200 hover:border-blue-300 hover:bg-blue-50'}`}>
                <div className="text-3xl mb-1">{m === 'text' ? '💬' : m === 'voice' ? '🎙️' : '📷'}</div>
                <div className="text-sm font-semibold capitalize text-gray-700">{m}</div>
              </button>
            ))}
          </div>

          {error && <div className="bg-red-50 border-l-4 border-red-500 text-red-700 px-4 py-3 rounded mb-4 text-sm">{error}</div>}

          {/* TEXT */}
          {method === 'text' && (
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {isMental ? 'Describe how you\'re feeling, stress levels, emotional concerns…' : 'Describe your symptoms, pain location, duration, intensity…'}
              </label>
              <textarea value={text} onChange={e => setText(e.target.value)} rows={5}
                placeholder="Be specific: duration, intensity, any triggers you've noticed…"
                className="w-full px-4 py-3 border border-gray-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-300 resize-none" />
              <button onClick={() => { if (!text.trim()) { setError('Please describe your symptoms.'); return } runAnalysis('text', text) }}
                disabled={loading}
                className="mt-4 w-full py-3 bg-gradient-to-r from-blue-500 to-blue-700 text-white font-semibold rounded-xl hover:shadow-lg transition-all disabled:opacity-50">
                {loading ? '⏳ Analysing…' : '✨ Analyse with AI'}
              </button>
            </div>
          )}

          {/* VOICE */}
          {method === 'voice' && (
            <div className="text-center py-8">
              {voiceState === 'idle' && (
                <>
                  <div className="text-6xl mb-4">🎙️</div>
                  <p className="text-gray-500 mb-6">Tap to start recording your symptoms</p>
                  <button onClick={startVoice} className="px-8 py-3 bg-gradient-to-r from-blue-500 to-blue-700 text-white font-semibold rounded-xl">▶ Start Recording</button>
                </>
              )}
              {voiceState === 'recording' && (
                <>
                  <div className="text-6xl mb-4 animate-pulse">🔴</div>
                  <p className="text-red-500 font-semibold mb-1">Recording…</p>
                  <p className="text-gray-400 mb-6">{fmt(voiceSeconds)}</p>
                  <button onClick={stopVoice} className="px-8 py-3 bg-red-500 text-white font-semibold rounded-xl">⏹ Stop Recording</button>
                </>
              )}
              {voiceState === 'done' && (
                <>
                  <div className="text-6xl mb-4">✅</div>
                  <p className="text-green-700 font-semibold mb-2">Recording complete</p>
                  <p className="text-gray-500 text-sm mb-6">{voiceTranscript.substring(0, 100)}{voiceTranscript.length > 100 ? '…' : ''}</p>
                  <div className="flex gap-3 justify-center">
                    <button onClick={() => setVoiceState('idle')} className="px-6 py-2.5 border border-gray-300 rounded-xl text-gray-600 hover:bg-gray-50">Re-record</button>
                    <button onClick={() => runAnalysis('voice', voiceTranscript)} disabled={loading}
                      className="px-6 py-2.5 bg-gradient-to-r from-blue-500 to-blue-700 text-white font-semibold rounded-xl disabled:opacity-50">
                      {loading ? 'Analysing…' : '✨ Analyse'}
                    </button>
                  </div>
                </>
              )}
            </div>
          )}

          {/* IMAGE */}
          {method === 'image' && (
            <div>
              {!imagePreview ? (
                <label className="block border-2 border-dashed border-gray-300 rounded-xl p-10 text-center cursor-pointer hover:border-blue-400 hover:bg-blue-50 transition-all">
                  <div className="text-5xl mb-3">📷</div>
                  <p className="text-gray-500 mb-1">Click to upload an image</p>
                  <p className="text-gray-400 text-sm">Skin conditions, rashes, injuries, medical reports</p>
                  <input type="file" accept="image/*" onChange={handleImage} className="hidden" />
                </label>
              ) : (
                <div>
                  <img src={imagePreview} alt="Preview" className="max-h-48 rounded-xl border border-gray-200 mb-4" />
                  <input type="text" value={imgDesc} onChange={e => setImgDesc(e.target.value)}
                    placeholder="Describe the image (e.g. Red rash on arm, appeared 2 days ago)"
                    className="w-full px-4 py-2.5 border border-gray-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-300 mb-4" />
                  <button onClick={() => runAnalysis('image', imgDesc || `Image: ${imageFile?.name}`, imageFile!)}
                    disabled={loading}
                    className="w-full py-3 bg-gradient-to-r from-blue-500 to-blue-700 text-white font-semibold rounded-xl disabled:opacity-50">
                    {loading ? 'Analysing…' : '✨ Analyse Image'}
                  </button>
                </div>
              )}
            </div>
          )}

          {loading && (
            <div className="mt-6 text-center">
              <div className="inline-block w-8 h-8 border-4 border-blue-200 border-t-blue-500 rounded-full animate-spin mb-3"></div>
              <p className="text-gray-500 text-sm">AI is analysing your health concern…</p>
            </div>
          )}

          <div className="mt-6 bg-blue-50 border-l-4 border-blue-400 px-4 py-3 rounded text-sm text-blue-800">
            <strong>💡 Tip:</strong> Be specific about duration, intensity, and patterns. Mention current medications or known allergies.
          </div>
        </div>
      </div>
    </div>
  )
}

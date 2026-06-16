import { useNavigate } from 'react-router-dom'

const LANGUAGES = [
  { code: 'en', name: 'English', native: 'English' },
  { code: 'hi', name: 'Hindi', native: 'हिन्दी' },
  { code: 'ta', name: 'Tamil', native: 'தமிழ்' },
  { code: 'te', name: 'Telugu', native: 'తెలుగు' },
  { code: 'kn', name: 'Kannada', native: 'ಕನ್ನಡ' },
  { code: 'ml', name: 'Malayalam', native: 'മലയാളം' },
  { code: 'mr', name: 'Marathi', native: 'मराठी' },
  { code: 'gu', name: 'Gujarati', native: 'ગુજરાતી' },
  { code: 'bn', name: 'Bengali', native: 'বাংলা' },
]

export default function LanguagePage() {
  const navigate = useNavigate()

  const select = (code: string, name: string) => {
    sessionStorage.setItem('hw_lang', code)
    sessionStorage.setItem('hw_lang_name', name)
    navigate('/health-type')
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-lg p-8 w-full max-w-xl">
        <div className="text-center mb-8">
          <div className="text-4xl mb-3">🌐</div>
          <h1 className="text-2xl font-bold text-gray-800">Choose Your Language</h1>
          <p className="text-gray-500 mt-1 text-sm">अपनी भाषा चुनें • Select your preferred language</p>
        </div>

        <div className="grid grid-cols-3 gap-3">
          {LANGUAGES.map(lang => (
            <button key={lang.code} onClick={() => select(lang.code, lang.name)}
              className="border-2 border-gray-200 rounded-xl p-4 text-center cursor-pointer hover:border-blue-400 hover:bg-blue-50 transition-all">
              <div className="font-semibold text-gray-800 text-sm">{lang.name}</div>
              <div className="text-gray-500 text-xs mt-0.5">{lang.native}</div>
            </button>
          ))}
        </div>

        <div className="mt-6 bg-blue-50 border-l-4 border-blue-400 px-4 py-3 rounded text-sm text-blue-800">
          <strong>Note:</strong> HealWise provides AI health analysis and home remedies in your selected language.
        </div>
      </div>
    </div>
  )
}

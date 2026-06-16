import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { useAuth } from './hooks/useAuth'
import LoginPage from './pages/LoginPage'
import LanguagePage from './pages/LanguagePage'
import HealthTypePage from './pages/HealthTypePage'
import InputPage from './pages/InputPage'
import AnalysisPage from './pages/AnalysisPage'
import EmergencyPage from './pages/EmergencyPage'
import HistoryPage from './pages/HistoryPage'

function PrivateRoute({ children }: { children: React.ReactNode }) {
  const token = localStorage.getItem('hw_token')
  return token ? <>{children}</> : <Navigate to="/login" replace />
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/" element={<PrivateRoute><LanguagePage /></PrivateRoute>} />
        <Route path="/health-type" element={<PrivateRoute><HealthTypePage /></PrivateRoute>} />
        <Route path="/input" element={<PrivateRoute><InputPage /></PrivateRoute>} />
        <Route path="/analysis" element={<PrivateRoute><AnalysisPage /></PrivateRoute>} />
        <Route path="/emergency" element={<PrivateRoute><EmergencyPage /></PrivateRoute>} />
        <Route path="/history" element={<PrivateRoute><HistoryPage /></PrivateRoute>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}

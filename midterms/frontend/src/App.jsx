import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { ImageProvider } from './ImageContext.jsx'
import GradientBackground from './components/GradientBackground.jsx'
import NavBar from './components/NavBar.jsx'
import PhoneMockup from './components/PhoneMockup.jsx'
import Landing from './pages/Landing.jsx'
import Results from './pages/Results.jsx'

export default function App() {
  return (
    <ImageProvider>
      <BrowserRouter>
        <GradientBackground />
        <NavBar />
        <PhoneMockup />
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/results" element={<Results />} />
        </Routes>
      </BrowserRouter>
    </ImageProvider>
  )
}

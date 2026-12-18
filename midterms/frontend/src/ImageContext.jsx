import { createContext, useContext, useEffect, useMemo, useState } from 'react'

const ImageContext = createContext(null)

export function ImageProvider({ children }) {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [hovering, setHovering] = useState(false)
  const [scanning, setScanning] = useState(false)

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return undefined
    }

    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const clear = () => {
    setFile(null)
    setHovering(false)
    setScanning(false)
  }

  const value = useMemo(
    () => ({
      file,
      previewUrl,
      setFile,
      clear,
      hovering,
      setHovering,
      scanning,
      setScanning,
    }),
    [file, previewUrl, hovering, scanning],
  )

  return (
    <ImageContext.Provider value={value}>{children}</ImageContext.Provider>
  )
}

export function useImage() {
  const context = useContext(ImageContext)
  if (!context) {
    throw new Error('useImage must be used within ImageProvider')
  }
  return context
}

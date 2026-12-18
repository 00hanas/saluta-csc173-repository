import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useImage } from '../ImageContext.jsx'

const MAX_FILE_SIZE = 10 * 1024 * 1024
const ALLOWED_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp'])
const ALLOWED_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp']

function isAllowedImage(file) {
  if (ALLOWED_TYPES.has(file.type)) {
    return true
  }
  const name = file.name.toLowerCase()
  return ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext))
}

function validateFile(file) {
  if (!isAllowedImage(file)) {
    return 'Please choose a PNG, JPG, JPEG, or WebP image.'
  }
  if (file.size > MAX_FILE_SIZE) {
    return 'That file is larger than 10 MB. Please choose a smaller image.'
  }
  return null
}

export default function Landing() {
  const { file, previewUrl, setFile, setHovering } = useImage()
  const [error, setError] = useState('')
  const [actionsVisible, setActionsVisible] = useState(false)
  const inputRef = useRef(null)
  const navigate = useNavigate()

  const applyFile = useCallback(
    (nextFile) => {
      if (!nextFile) {
        return
      }
      const message = validateFile(nextFile)
      if (message) {
        setError(message)
        return
      }
      setError('')
      setHovering(false)
      setFile(nextFile)
    },
    [setFile, setHovering],
  )

  useEffect(() => {
    if (!file) {
      setActionsVisible(false)
      return undefined
    }
    const timer = window.setTimeout(() => setActionsVisible(true), 1100)
    return () => window.clearTimeout(timer)
  }, [file])

  useEffect(() => {
    const onDragOver = (event) => {
      event.preventDefault()
      if (!file) {
        setHovering(true)
      }
    }
    const onDragLeave = (event) => {
      if (event.relatedTarget === null) {
        setHovering(false)
      }
    }
    const onDrop = (event) => {
      event.preventDefault()
      setHovering(false)
      applyFile(event.dataTransfer.files?.[0])
    }

    window.addEventListener('dragover', onDragOver)
    window.addEventListener('dragleave', onDragLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragover', onDragOver)
      window.removeEventListener('dragleave', onDragLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [file, setHovering, applyFile])

  useEffect(() => {
    return () => setHovering(false)
  }, [setHovering])

  return (
    <main className={`page landing ${previewUrl ? 'has-preview' : ''}`}>
      <section className={`landing-copy ${previewUrl ? 'is-hidden' : ''}`}>
        <h1>
          A Closer Look at
          <br />
          Mobile Interfaces
        </h1>
        <p className="lede">
          Classify mobile UI screens using Vision Transformer.
        </p>

        <div
          className="drop-prompt"
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              inputRef.current?.click()
            }
          }}
          onMouseEnter={() => setHovering(true)}
          onMouseLeave={() => setHovering(false)}
        >
          <span className="drop-title">Drop a screenshot here</span>
          <span className="drop-sub">Or click to browse</span>
          <span className="hint">PNG, JPG, or WebP · up to 10 MB</span>
          <span className="drop-arrow" aria-hidden="true">
            ↓
          </span>
        </div>
        {error ? (
          <p className="inline-error" role="alert">
            {error}
          </p>
        ) : null}
      </section>

      <div
        className="phone-hit"
        onMouseEnter={() => {
          if (!file) setHovering(true)
        }}
        onMouseLeave={() => setHovering(false)}
        onClick={() => {
          if (!file) inputRef.current?.click()
        }}
      />

      <div className={`preview-actions ${actionsVisible ? 'is-visible' : ''}`}>
        <button
          type="button"
          className="pill-button"
          onClick={() => navigate('/results')}
        >
          Analyze
        </button>
        <button
          type="button"
          className="text-button"
          onClick={() => {
            setFile(null)
            setError('')
          }}
        >
          Return
        </button>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
        hidden
        onChange={(event) => {
          applyFile(event.target.files?.[0])
          event.target.value = ''
        }}
      />
    </main>
  )
}

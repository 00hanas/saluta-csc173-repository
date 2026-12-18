import { useEffect, useState } from 'react'
import { Navigate, useNavigate } from 'react-router-dom'
import { predictScreenshot } from '../api.js'
import { useImage } from '../ImageContext.jsx'

function formatPercent(probability) {
  return `${(probability * 100).toFixed(1)}%`
}

function formatLabel(label) {
  return label.replaceAll('_', ' ')
}

export default function Results() {
  const { file, previewUrl, clear, setScanning } = useImage()
  const navigate = useNavigate()
  const [predictions, setPredictions] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [retryCount, setRetryCount] = useState(0)

  useEffect(() => {
    if (!file) {
      return undefined
    }

    const controller = new AbortController()
    setLoading(true)
    setScanning(true)
    setError('')
    setPredictions(null)

    predictScreenshot(file, controller.signal)
      .then((data) => {
        setPredictions(data.predictions ?? [])
      })
      .catch((err) => {
        if (err.name === 'AbortError') {
          return
        }
        setError(err.message || 'Could not classify this screenshot.')
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false)
          setScanning(false)
        }
      })

    return () => {
      controller.abort()
      setScanning(false)
    }
  }, [file, retryCount, setScanning])

  if (!file || !previewUrl) {
    return <Navigate to="/" replace />
  }

  const top = predictions?.[0]
  const rest = predictions?.slice(1) ?? []
  const unsure = top && top.probability < 0.5

  return (
    <main className="page results">
      <section className={`results-panel ${loading || error || top ? 'is-visible' : ''}`}>
        {loading ? (
          <p className="status" role="status">
            Analyzing screenshot…
          </p>
        ) : null}

        {error ? (
          <div className="error-state" role="alert">
            <p>{error}</p>
            <button
              type="button"
              className="pill-button"
              onClick={() => setRetryCount((count) => count + 1)}
            >
              Try again
            </button>
          </div>
        ) : null}

        {!loading && !error && top ? (
          <>
            <p className="kicker">Predicted Category</p>
            <h1 className="top-label">{formatLabel(top.label)}</h1>
            <p className="confidence">{formatPercent(top.probability)} confidence</p>

            {unsure ? (
              <p className="unsure" role="note">
                The model is unsure about this screenshot. Treat this as a
                suggestion, not a definite category.
              </p>
            ) : null}

            {rest.length ? (
              <div className="other-block">
                <p className="kicker">Other predictions</p>
                <ul className="other-list">
                  {rest.map((item) => (
                    <li key={item.label}>
                      <span>{formatLabel(item.label)}</span>
                      <span>{formatPercent(item.probability)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </>
        ) : null}

        {!loading ? (
          <p className="footnote">
            The model is about 50% accurate overall and was trained on 20
            Android design categories, so treat results as suggestions.
          </p>
        ) : null}

        <button
          type="button"
          className="pill-button analyze-another"
          onClick={() => {
            clear()
            navigate('/')
          }}
        >
          Analyze Another
        </button>
      </section>
    </main>
  )
}

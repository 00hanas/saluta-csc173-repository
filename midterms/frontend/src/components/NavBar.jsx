import { useState } from 'react'
import { Link } from 'react-router-dom'

const PANELS = {
  how: {
    title: 'How it works',
    body: [
      'Drop a mobile app screenshot onto the page, or click to browse.',
      'SCOPE sends the image to a Vision Transformer trained on 20 Android UI categories.',
      'You get a top prediction with a confidence score, plus the next-best guesses. Treat them as suggestions — overall accuracy is about 50%.',
    ],
  },
  about: {
    title: 'About',
    body: [
      'SCOPE is a demo for mobile UI screen classification. It is not a usability evaluator and does not judge whether a design is good.',
      'The model was trained on 20 Android design categories such as login, list, settings, and gallery. Predictions are probabilistic, so confidence is always shown.',
    ],
  },
}

export default function NavBar() {
  const [panel, setPanel] = useState(null)
  const active = panel ? PANELS[panel] : null

  return (
    <>
      <header className="nav-wrap">
        <nav className="nav-pill" aria-label="Primary">
          <Link to="/" className="nav-brand">
            SCOPE
          </Link>
          <div className="nav-links">
            <button type="button" onClick={() => setPanel('how')}>
              How it works
            </button>
            <button type="button" onClick={() => setPanel('about')}>
              About
            </button>
          </div>
        </nav>
      </header>

      {active ? (
        <div
          className="info-overlay"
          role="dialog"
          aria-modal="true"
          aria-labelledby="info-title"
          onClick={() => setPanel(null)}
        >
          <div className="info-card" onClick={(event) => event.stopPropagation()}>
            <h2 id="info-title">{active.title}</h2>
            {active.body.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
            <button type="button" className="pill-button" onClick={() => setPanel(null)}>
              Close
            </button>
          </div>
        </div>
      ) : null}
    </>
  )
}

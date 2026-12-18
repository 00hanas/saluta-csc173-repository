import { useLocation } from 'react-router-dom'
import { useImage } from '../ImageContext.jsx'

export default function PhoneMockup() {
  const { file, previewUrl, hovering, scanning } = useImage()
  const { pathname } = useLocation()

  const pose =
    pathname.startsWith('/results') && file
      ? 'results'
      : file
        ? 'preview'
        : hovering
          ? 'hover'
          : 'landing'

  return (
    <div className="phone-stage" data-pose={pose} aria-hidden={!file}>
      <div className="phone-rig">
        <div className="phone-screen">
          {previewUrl ? (
            <img
              className="phone-screenshot"
              src={previewUrl}
              alt=""
              draggable="false"
            />
          ) : null}
          {scanning ? <div className="phone-scan" /> : null}
        </div>
        <img
          className="phone-frame"
          src="/phone-in-hand.png"
          alt=""
          draggable="false"
        />
      </div>
    </div>
  )
}

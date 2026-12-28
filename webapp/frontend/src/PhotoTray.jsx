import { useEffect, useRef, useState } from 'react'
import { getJSON } from './api.js'

// Roboflow renames photos to name_jpg.rf.<hash>.jpg; show the original name.
const shortName = (n) => n.replace(/_(jpe?g|png|webp|bmp)\.rf\.[0-9a-f]+(?=\.\w+$)/i, '')

const photoUrl = (g, name, thumb) =>
  `/api/picker/${encodeURIComponent(g)}/${encodeURIComponent(name)}${thumb ? '?thumb=1' : ''}`

// A strip of photos to test without uploading one. The mouse wheel scrolls it sideways;
// clicking a photo hands it to onPick as a File, exactly like a chosen or dropped file.
export default function PhotoTray({ onPick, disabled }) {
  const [groups, setGroups] = useState([])
  const [tab, setTab] = useState(null)
  const [picked, setPicked] = useState('')
  const [loading, setLoading] = useState('')
  const [error, setError] = useState('')
  const stripRef = useRef(null)
  const group = groups.find((g) => g.id === tab)

  useEffect(() => {
    getJSON('/api/picker')
      .then((j) => { setGroups(j.groups); setTab(j.groups[0]?.id ?? null) })
      .catch((e) => setError(`The photo tray could not load: ${e.message}`))
  }, [])

  // Vertical wheel turns into sideways scrolling while there is room; at either end the page scrolls on.
  useEffect(() => {
    const el = stripRef.current
    if (!el) return
    el.scrollLeft = 0
    const onWheel = (e) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return
      const max = el.scrollWidth - el.clientWidth
      const step = e.deltaMode === 1 ? e.deltaY * 40 : e.deltaY
      if ((step < 0 && el.scrollLeft <= 0) || (step > 0 && el.scrollLeft >= max - 1)) return
      e.preventDefault()
      el.scrollLeft += step
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [tab, groups])

  async function pick(name) {
    if (disabled || loading) return
    const id = `${tab}/${name}`
    setLoading(id); setError('')
    try {
      const res = await fetch(photoUrl(tab, name))
      if (!res.ok) throw new Error(res.statusText)
      const blob = await res.blob()
      setPicked(id)
      onPick(new File([blob], shortName(name), { type: blob.type || 'image/jpeg' }))
    } catch (e) {
      setError(`This photo could not be loaded: ${e.message}`)
    } finally {
      setLoading('')
    }
  }

  if (!groups.length && !error) return null

  return (
    <div className="tray">
      <div className="tray-head">
        <span className="tray-title">Or pick one of my photos</span>
        <div className="tray-tabs" role="tablist" aria-label="Photo groups">
          {groups.map((g) => (
            <button key={g.id} type="button" role="tab" aria-selected={g.id === tab}
              className={`tray-tab ${g.id === tab ? 'is-on' : ''}`} onClick={() => setTab(g.id)}>
              {g.label} <span className="tray-count num">{g.photos.length}</span>
            </button>
          ))}
        </div>
      </div>

      {group && !group.photos.length && (
        <p className="tray-empty">
          No photos yet. Put JPG, PNG or WebP files in <code>{group.folder}</code> and reload the page.
        </p>
      )}

      {group && group.photos.length > 0 && (
        <div className="tray-strip" ref={stripRef} role="tabpanel" aria-label={`${group.label} photos`}>
          {group.photos.map((name) => {
            const id = `${group.id}/${name}`
            return (
              <button key={id} type="button" title={shortName(name)} disabled={disabled}
                className={`tray-photo ${picked === id ? 'is-picked' : ''} ${loading === id ? 'is-loading' : ''}`}
                onClick={() => pick(name)}>
                <img src={photoUrl(group.id, name, true)} alt={shortName(name)} loading="lazy" decoding="async" />
              </button>
            )
          })}
        </div>
      )}

      {error && <p className="notice is-error">{error}</p>}
    </div>
  )
}

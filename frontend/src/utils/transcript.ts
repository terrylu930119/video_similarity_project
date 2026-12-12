// Excerpts are for manual review only. Keep the original punctuation and spacing.
type Range = { start: number; end: number }
const previewSize = 80

function* phrases(text: string, byCharacter: boolean) {
  const pattern = byCharacter ? /[\p{L}\p{N}]/gu : /[\p{L}\p{N}']+/gu
  const window: { word: string; index: number }[] = []
  const length = byCharacter ? 4 : 3
  for (const match of text.matchAll(pattern)) {
    window.push({ word: match[0].toLowerCase(), index: match.index })
    if (window.length < length) continue
    yield {
      key: window.map((w) => w.word).join(' '),
      start: window[0].index,
      end: match.index + match[0].length,
    }
    window.shift()
  }
}

function sharedRanges(source: string, other: string) {
  const ranges: Range[] = []
  if (!source || !other) return ranges
  const byCharacter = /[\u3040-\u9fff\uac00-\ud7af]/.test(source)
  const keys = new Set<string>()
  for (const { key } of phrases(other, byCharacter)) keys.add(key)
  for (const { key, start, end } of phrases(source, byCharacter)) {
    if (!keys.has(key)) continue
    const last = ranges[ranges.length - 1]
    if (last && last.end >= start) last.end = end
    else ranges.push({ start, end })
  }
  return ranges
}

export function transcriptExcerpt(source: string, other: string, expanded: boolean) {
  const ranges = sharedRanges(source, other)
  // Show context around the longest match even when it occurs late in the recording.
  const best = ranges.reduce<Range>((a, b) => (b.end - b.start > a.end - a.start ? b : a), { start: 0, end: 0 })
  let start = expanded ? 0 : Math.max(0, Math.min(best.start - 12, source.length - previewSize))
  if (start && /[\uDC00-\uDFFF]/.test(source.charAt(start))) start--
  let end = expanded ? source.length : Math.min(source.length, start + previewSize)
  if (/[\uD800-\uDBFF]/.test(source.charAt(end - 1))) end++
  const tokens: { hit: boolean; text: string }[] = []
  if (start) tokens.push({ hit: false, text: '…' })
  let cursor = start
  for (const range of ranges) {
    if (range.end <= start) continue
    if (range.start >= end) break
    const left = Math.max(start, range.start)
    if (left > cursor) tokens.push({ hit: false, text: source.slice(cursor, left) })
    cursor = Math.min(end, range.end)
    tokens.push({ hit: true, text: source.slice(left, cursor) })
  }
  if (cursor < end) tokens.push({ hit: false, text: source.slice(cursor, end) })
  if (end < source.length) tokens.push({ hit: false, text: '…' })
  if (!source) tokens.push({ hit: false, text: '—' })
  return { tokens, truncated: start > 0 || end < source.length }
}

import type { Citation } from "../../services/api"

/**
 * Citation numbering shared by the inline `[n]` anchors and the citation
 * cards.
 *
 * The BFF numbers inline anchors per unique `file_id` (first appearance in
 * the answer text), while the cards are numbered per `(file_id, quote)`
 * pair. When one file is cited with several quotes the two numberings
 * disagree, so the UI re-indexes the inline anchors to match the cards.
 */

const ANCHOR_PATTERN = /\[(\d+)\]/g

/** Drop duplicate citations (same file_id and quote), keeping first-seen order. */
export function uniqueCitations(citations: Citation[]): Citation[] {
  const seen = new Set<string>()
  const unique: Citation[] = []
  for (const citation of citations) {
    const key = `${citation.file_id}\u0000${citation.quote ?? ""}`
    if (seen.has(key)) continue
    seen.add(key)
    unique.push(citation)
  }
  return unique
}

/**
 * Rewrite inline `[n]` anchors in an assistant message so each anchor
 * points at the number of the first citation card for that file.
 *
 * Anchor `n` refers to the n-th distinct file in the citation list (the BFF
 * sorts citations into anchor order); its replacement is the 1-based index
 * of that file's first card. Anchors that do not line up with a known file
 * (e.g. plain bracketed text, or a cited file without annotations) are
 * left untouched.
 */
export function reindexCitationAnchors(content: string, citations: Citation[]): string {
  const unique = uniqueCitations(citations)
  if (unique.length === 0) return content

  const firstCardByFile = new Map<string, number>()
  unique.forEach((citation, index) => {
    if (!firstCardByFile.has(citation.file_id)) {
      firstCardByFile.set(citation.file_id, index + 1)
    }
  })

  const fileOrder = [...firstCardByFile.keys()]
  return content.replace(ANCHOR_PATTERN, (anchor, digits: string) => {
    const fileIndex = Number(digits)
    if (fileIndex < 1 || fileIndex > fileOrder.length) return anchor
    return `[${firstCardByFile.get(fileOrder[fileIndex - 1])}]`
  })
}

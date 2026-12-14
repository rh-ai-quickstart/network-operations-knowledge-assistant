import { describe, expect, it } from "vitest"
import type { Citation } from "../../services/api"
import { reindexCitationAnchors, uniqueCitations } from "./citationNumbering"

/** One file cited with two quotes plus a second file, in card order. */
const MULTI_QUOTE: Citation[] = [
  { file_id: "file-a", filename: "bgp-flap-recovery.md", quote: "quote A1", score: 0.9 },
  { file_id: "file-a", filename: "bgp-flap-recovery.md", quote: "quote A2", score: 0.8 },
  { file_id: "file-b", filename: "amf-registration.md", quote: "quote B1", score: 0.7 },
]

describe("reindexCitationAnchors", () => {
  it("re-indexes file-keyed anchors to the first card of that file", () => {
    // The BFF numbers anchors per file: [1]=file-a, [2]=file-b. The cards
    // are numbered per (file_id, quote): 1=A1, 2=A2, 3=B1 — so the [2]
    // anchor pointing at file-b must become [3].
    const content = "Check [1] first, then [1] again, and [2] for transport."
    expect(reindexCitationAnchors(content, MULTI_QUOTE)).toBe(
      "Check [1] first, then [1] again, and [3] for transport.",
    )
  })

  it("leaves anchors that do not match a cited file untouched", () => {
    const content = "See [3] and also [0] and maybe [42]."
    expect(reindexCitationAnchors(content, MULTI_QUOTE)).toBe(content)
  })

  it("returns the content unchanged when there are no citations", () => {
    expect(reindexCitationAnchors("Plain answer [1].", [])).toBe("Plain answer [1].")
  })

  it("numbers anchors across distinct files in citation order", () => {
    const citations: Citation[] = [
      { file_id: "file-x", filename: null, quote: "x", score: null },
      { file_id: "file-y", filename: null, quote: "y1", score: null },
      { file_id: "file-y", filename: null, quote: "y2", score: null },
      { file_id: "file-z", filename: null, quote: "z", score: null },
    ]
    // Anchors: [1]=x → card 1, [2]=y → card 2, [3]=z → card 4.
    expect(reindexCitationAnchors("[1] [2] [3]", citations)).toBe("[1] [2] [4]")
  })

  it("daggers an anchor its marker-stamped file has no citation for", () => {
    // APPENG-7268/7272: file-a got anchor [1] but produced no citation card;
    // file-b is anchor [2] and is the only card. [1] must not shift onto
    // file-b's card, and must not render identical to a live reference
    // either — it keeps its number with a dagger.
    const citations: Citation[] = [
      {
        file_id: "file-b",
        filename: "amf-registration.md",
        quote: "quote B1",
        score: 0.7,
        anchor: 2,
      },
    ]
    expect(reindexCitationAnchors("Check [1], then [2].", citations)).toBe("Check [1]†, then [1].")
  })

  it("daggers anchored markers when only orphan citations survive", () => {
    // APPENG-7272: file-a and file-b were stamped with anchors [1] and [2]
    // but produced no annotation; the only surviving citation is an orphan
    // whose anchor is null. Anchor mode is keyed off anchor-field presence,
    // so the markers must not re-bind positionally onto the orphan's card,
    // and must be distinguishable from a valid reference to it.
    const citations: Citation[] = [
      { file_id: "file-c", filename: null, quote: "orphan", score: null, anchor: null },
    ]
    expect(reindexCitationAnchors("Answer [1] and [2].", citations)).toBe("Answer [1]† and [2]†.")
  })

  it("binds anchors by the BFF anchor map even when citations arrive unsorted", () => {
    const citations: Citation[] = [
      { file_id: "file-orphan", filename: null, quote: "orphan", score: null, anchor: null },
      { file_id: "file-b", filename: null, quote: "b", score: null, anchor: 2 },
      { file_id: "file-a", filename: null, quote: "a", score: null, anchor: 1 },
    ]
    // Cards: orphan=1, b=2, a=3. Anchor [1]=a → card 3, [2]=b → card 2.
    expect(reindexCitationAnchors("[2] and [1]", citations)).toBe("[2] and [3]")
  })

  it("keeps one anchor per first card when a file has multiple quotes", () => {
    const citations: Citation[] = [
      { file_id: "file-a", filename: null, quote: "a1", score: null, anchor: 1 },
      { file_id: "file-a", filename: null, quote: "a2", score: null, anchor: 1 },
    ]
    expect(reindexCitationAnchors("See [1].", citations)).toBe("See [1].")
  })

  it("keeps the dagger only on unclaimed anchors when valid ones sit alongside", () => {
    // The ticket scenario end to end: [1] is an unannotated marker file
    // (anchor 1, no card) while [2] is a real card, renumbered to 1. The
    // rendered text must let a reader tell them apart.
    const citations: Citation[] = [
      {
        file_id: "file-b",
        filename: "amf-registration.md",
        quote: "quote B1",
        score: 0.7,
        anchor: 2,
      },
    ]
    expect(reindexCitationAnchors("See [1] and [2].", citations)).toBe("See [1]† and [1].")
  })
})

describe("uniqueCitations", () => {
  it("drops duplicate (file_id, quote) pairs, keeping first-seen order", () => {
    const duplicated = [...MULTI_QUOTE, MULTI_QUOTE[1], MULTI_QUOTE[2]]
    expect(uniqueCitations(duplicated)).toEqual(MULTI_QUOTE)
  })

  it("keeps citations that share a file but differ in quote", () => {
    expect(uniqueCitations(MULTI_QUOTE)).toHaveLength(3)
  })
})

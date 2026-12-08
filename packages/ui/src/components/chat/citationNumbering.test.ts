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

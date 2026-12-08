import { Card, CardHeader, CardTitle, ExpandableSection, Label } from "@patternfly/react-core"
import type { Citation } from "../../services/api"
import { uniqueCitations } from "./citationNumbering"

/**
 * Retrieved-runbook citations attached to an assistant message, as numbered
 * reference notes. Each card is collapsed to its source filename until
 * clicked, then reveals the retrieved passage (demo-script: "click one to
 * show the retrieved passage it came from"). Cards are numbered per
 * (file_id, quote) pair — the same numbering the inline `[n]` anchors are
 * re-indexed to — and show the passage relevance score when the backend
 * supplies one.
 */
export function Citations({ citations }: { citations: Citation[] }) {
  const unique = uniqueCitations(citations)
  if (unique.length === 0) return null
  return (
    <div className="citations" aria-label="Citations">
      {unique.map((citation, index) => (
        <CitationCard key={`${citation.file_id}-${index}`} citation={citation} index={index} />
      ))}
    </div>
  )
}

function CitationCard({ citation, index }: { citation: Citation; index: number }) {
  const filename = citation.filename ?? citation.file_id
  return (
    <Card isCompact className="citation-card">
      <CardHeader className="citation-header">
        <span className="citation-index" aria-hidden="true">
          {index + 1}
        </span>
        {citation.quote ? (
          <ExpandableSection
            className="citation-expander"
            toggleContent={<span className="citation-filename">{filename}</span>}
          >
            <blockquote className="citation-quote">{citation.quote}</blockquote>
          </ExpandableSection>
        ) : (
          <CardTitle className="citation-filename">{filename}</CardTitle>
        )}
        {citation.score != null ? (
          <Label isCompact color="blue" className="citation-score">
            {`relevance ${citation.score.toFixed(2)}`}
          </Label>
        ) : null}
      </CardHeader>
    </Card>
  )
}

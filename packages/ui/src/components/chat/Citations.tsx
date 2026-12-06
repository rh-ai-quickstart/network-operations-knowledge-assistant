import { Card, CardHeader, CardTitle, ExpandableSection } from "@patternfly/react-core"
import type { Citation } from "../../services/api"

/**
 * Retrieved-runbook citations attached to an assistant message, as numbered
 * reference notes. Each card is collapsed to its source filename until
 * clicked, then reveals the retrieved passage (demo-script: "click one to
 * show the retrieved passage it came from").
 */
export function Citations({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null
  return (
    <div className="citations" aria-label="Citations">
      {citations.map((citation, index) => (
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
      </CardHeader>
    </Card>
  )
}

import type { ServiceHealth } from "../../services/api"

interface DiagramNode {
  id: string
  label: string
  sublabel: string
  x: number
  y: number
}

interface EdgeLabelPlacement {
  x: number
  y: number
  anchor?: "start" | "middle" | "end"
}

interface DiagramEdge {
  from: string
  to: string
  label: string
  /** Edge route: "straight" between node centers, or an explicit path. */
  path: string
  /** Explicit label position, for edges whose midpoint sits on the line
     itself (e.g. the vertical retrieve edge). */
  labelAt?: EdgeLabelPlacement
}

const NODE_WIDTH = 130
const NODE_HEIGHT = 52

const NODES: DiagramNode[] = [
  { id: "user", label: "NOC engineer", sublabel: "chat queries", x: 20, y: 40 },
  { id: "ui", label: "UI", sublabel: "nginx SPA", x: 180, y: 40 },
  { id: "bff", label: "BFF", sublabel: "chat API", x: 340, y: 40 },
  { id: "ogx", label: "OGX", sublabel: "RAG engine", x: 520, y: 40 },
  { id: "model", label: "Model serving", sublabel: "llama.cpp / vLLM", x: 700, y: 40 },
  { id: "s4", label: "S4 storage", sublabel: "corpus + models", x: 180, y: 190 },
  { id: "seed", label: "Seed job", sublabel: "chunk + embed", x: 340, y: 190 },
  { id: "guardrails", label: "Guardrails", sublabel: "fail-closed checks", x: 340, y: 126 },
  { id: "vector-store", label: "pgvector", sublabel: "vector store", x: 520, y: 190 },
  { id: "mlflow", label: "MLflow", sublabel: "model registry", x: 700, y: 190 },
]

const EDGES: DiagramEdge[] = [
  { from: "user", to: "ui", label: "", path: "M 150 66 L 180 66" },
  { from: "ui", to: "bff", label: "", path: "M 310 66 L 340 66" },
  { from: "bff", to: "ogx", label: "responses", path: "M 470 66 L 520 66" },
  { from: "ogx", to: "model", label: "generate", path: "M 650 66 L 700 66" },
  {
    from: "ogx",
    to: "vector-store",
    label: "retrieve",
    path: "M 585 92 L 585 190",
    // The midpoint of this vertical edge lies on the line itself; place
    // the label beside it instead of across it.
    labelAt: { x: 593, y: 145, anchor: "start" },
  },
  { from: "s4", to: "seed", label: "corpus", path: "M 310 216 L 340 216" },
  { from: "seed", to: "ogx", label: "ingest", path: "M 470 200 L 545 92" },
  {
    from: "bff",
    to: "guardrails",
    label: "moderate when enabled",
    path: "M 405 92 L 405 126",
    labelAt: { x: 413, y: 112, anchor: "start" },
  },
  {
    from: "mlflow",
    to: "model",
    label: "checkpoint",
    path: "M 765 190 L 765 92",
    labelAt: { x: 773, y: 145, anchor: "start" },
  },
]

const STATUS_LABELS: Record<ServiceHealth, string> = {
  up: "healthy",
  down: "down",
  unknown: "unknown",
}

const LEGEND_ITEMS: ServiceHealth[] = ["up", "down", "unknown"]

const NODES_BY_ID = new Map(NODES.map((node) => [node.id, node]))

/** Node lookup for edge endpoints — fails loudly if EDGES references an unknown id. */
function nodeById(id: string): DiagramNode {
  const node = NODES_BY_ID.get(id)
  if (!node) throw new Error(`unknown diagram node: ${id}`)
  return node
}

function center(node: DiagramNode) {
  return { cx: node.x + NODE_WIDTH / 2, cy: node.y + NODE_HEIGHT / 2 }
}

/**
 * Static architecture/workflow map with live status coloring: the query
 * path (user → UI → BFF → OGX → model), retrieval (OGX → pgvector), the
 * ingestion path (S4 → seed job → OGX), and the fine-tuned checkpoint
 * registered in MLflow for the model server. Node, edge, and status colors
 * come from the --noka-diagram-* CSS variables, so the diagram follows
 * the app theme.
 */
export function WorkflowDiagram({ statuses }: { statuses: Record<string, ServiceHealth> }) {
  const healthOf = (node: DiagramNode): ServiceHealth => {
    if (node.id === "user") return "up"
    if (node.id === "ui") return "up" // self — it is rendering
    if (node.id === "seed") return "unknown" // one-shot job, not probed
    // Remaining node ids match the /api/status service names.
    return statuses[node.id] ?? "unknown"
  }
  return (
    <>
      <svg
        viewBox="0 0 860 280"
        className="workflow-diagram"
        role="img"
        aria-label="Architecture workflow: NOC engineer chats through the UI and BFF to OGX, which retrieves from pgvector and generates with the model server; the S4 seed job ingests the corpus into OGX. MLflow registers the fine-tuned checkpoint that the model server runs. When Guardrails is enabled, the BFF releases only approved content."
      >
        <defs>
          <marker
            id="arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY={5}
            markerWidth={7}
            markerHeight={7}
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" className="workflow-arrow" />
          </marker>
        </defs>
        {/* Paint order: edge paths, then nodes, then edge labels last so
            nodes never cover a label that reaches into a node's band. */}
        {EDGES.map((edge) => (
          <path
            key={`${edge.from}-${edge.to}`}
            d={edge.path}
            fill="none"
            className="workflow-edge"
            strokeWidth="1.5"
            markerEnd="url(#arrow)"
          />
        ))}
        {NODES.map((node) => {
          const health = healthOf(node)
          return (
            <g key={node.id}>
              <rect
                x={node.x}
                y={node.y}
                width={NODE_WIDTH}
                height={NODE_HEIGHT}
                rx="6"
                className={`workflow-node workflow-node--${health}`}
              />
              <text
                x={node.x + NODE_WIDTH / 2}
                y={node.y + 22}
                textAnchor="middle"
                className="workflow-node-label"
              >
                {node.label}
              </text>
              <text
                x={node.x + NODE_WIDTH / 2}
                y={node.y + 38}
                textAnchor="middle"
                className="workflow-node-sublabel"
              >
                {node.sublabel}
              </text>
              <circle
                cx={node.x + NODE_WIDTH - 10}
                cy={node.y + 10}
                r="5"
                className={`workflow-status-dot workflow-status-dot--${health}`}
              >
                <title>{`${node.label}: ${STATUS_LABELS[health]}`}</title>
              </circle>
            </g>
          )
        })}
        {EDGES.map((edge) => {
          if (!edge.label) return null
          const from = center(nodeById(edge.from))
          const to = center(nodeById(edge.to))
          const placement = edge.labelAt ?? {
            x: (from.cx + to.cx) / 2,
            y: (from.cy + to.cy) / 2 - 6,
          }
          return (
            <text
              key={`label-${edge.from}-${edge.to}`}
              x={placement.x}
              y={placement.y}
              textAnchor={placement.anchor ?? "middle"}
              className="workflow-edge-label"
            >
              {edge.label}
            </text>
          )
        })}
      </svg>
      {/* Status-color key: the node dots carry no text of their own, and
          their <title> tooltips are hover-only. */}
      <ul className="workflow-legend">
        {LEGEND_ITEMS.map((health) => (
          <li key={health} className="workflow-legend-item">
            <span
              className={`workflow-legend-dot workflow-legend-dot--${health}`}
              aria-hidden="true"
            />
            {STATUS_LABELS[health]}
          </li>
        ))}
      </ul>
      <p>
        With GPU fine-tuning enabled, <code>make up</code> submits a Data Science Pipelines run.
        Training Hub applies OSFT to GPT-OSS 20B using generated or reused data. The gate compares
        the base model, OSFT alone, and OSFT with RAG. After a pass, the pipeline stages the
        checkpoint in S4 and registers it in MLflow. <code>make up</code> verifies the run receipts
        before activating the checkpoint.
      </p>
    </>
  )
}

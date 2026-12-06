const SSE_DATA_PREFIX = "data: "

export interface Deps {
  status: "ok" | "degraded"
  unavailable?: string[]
}

export interface ReadinessResponse {
  status: string
  checks: Record<string, boolean>
}

export interface Citation {
  file_id: string
  filename: string | null
  quote: string | null
  /** Passage relevance score from OGX file_search results, when available. */
  score: number | null
}

export interface SessionSummary {
  id: string
  preview: string
  created_at: number
  message_count: number
}

export interface StoredMessage {
  role: "user" | "assistant"
  content: string
  /** Present on assistant messages; older sessions may lack the key. */
  citations?: Citation[]
}

export type ServiceHealth = "up" | "down" | "unknown"

export interface ServiceStatus {
  name: string
  status: ServiceHealth
  latency_ms: number | null
  detail: string
}

export interface StatusResponse {
  status: "ok" | "degraded"
  services: ServiceStatus[]
  unavailable: string[]
  checked_at: number
}

export type ChatEvent =
  | { type: "session"; session_id: string }
  | { type: "delta"; text: string }
  | { type: "citations"; citations: Citation[] }
  | { type: "done"; model: string | null; deps: Deps }

/** Base URL of the BFF — VITE_API_BASE_URL in dev, same-origin (nginx proxy) in containers. */
export function getBaseUrl(): string {
  return import.meta.env.VITE_API_BASE_URL ?? ""
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  const response = await fetch(`${getBaseUrl()}/ready`)
  if (!response.ok) {
    throw new Error(`readiness request failed: ${response.status}`)
  }
  return (await response.json()) as ReadinessResponse
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${getBaseUrl()}${path}`, init)
  if (!response.ok) {
    throw new Error(`request failed (${path}): ${response.status}`)
  }
  return (await response.json()) as T
}

export function fetchServiceStatus(): Promise<StatusResponse> {
  return fetchJson<StatusResponse>("/api/status")
}

export function fetchSessions(): Promise<SessionSummary[]> {
  return fetchJson<SessionSummary[]>("/api/sessions")
}

export function fetchSession(
  id: string,
): Promise<{ session_id: string; messages: StoredMessage[] }> {
  return fetchJson(`/api/sessions/${id}`)
}

export async function deleteSession(id: string): Promise<void> {
  const response = await fetch(`${getBaseUrl()}/api/sessions/${id}`, { method: "DELETE" })
  if (!response.ok) {
    throw new Error(`delete session failed: ${response.status}`)
  }
}

export async function streamChat(
  message: string,
  sessionId: string | null,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${getBaseUrl()}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId }),
    signal,
  })
  if (!response.ok || !response.body) {
    throw new Error(`chat request failed: ${response.status}`)
  }
  for await (const event of parseSseStream(response.body)) {
    onEvent(event)
    // The BFF always emits `done` last. Treat it as the terminal event so
    // the streaming state never depends on the connection closing — a
    // lingering proxy or keepalive would otherwise leave the composer
    // locked ("send" disabled) long after the answer finished.
    if (event.type === "done") break
  }
}

/** Parse `data: {...}` SSE frames from a byte stream, buffering partial frames. */
export async function* parseSseStream(body: ReadableStream<Uint8Array>): AsyncGenerator<ChatEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const frames = buffer.split("\n\n")
      buffer = frames.pop() ?? ""
      for (const frame of frames) {
        const dataLine = frame.split("\n").find((line) => line.startsWith(SSE_DATA_PREFIX))
        if (dataLine) {
          yield JSON.parse(dataLine.slice(SSE_DATA_PREFIX.length)) as ChatEvent
        }
      }
    }
  } finally {
    // Release the connection when the consumer stops early (the `done`
    // break or an abort); a no-op once the stream ended naturally.
    await reader.cancel().catch(() => {})
  }
}

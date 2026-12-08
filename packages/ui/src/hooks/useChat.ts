import { useCallback, useEffect, useRef, useState } from "react"
import { fetchSession, streamChat, type ChatEvent, type Citation, type Deps } from "../services/api"

export interface ChatMessage {
  role: "user" | "assistant"
  content: string
  citations: Citation[]
}

const CHAT_ERROR_MESSAGE = "Failed to reach the assistant backend. Please retry."

interface StreamCollector {
  assistantText: string
  citations: Citation[]
}

/**
 * Chat state machine: streaming SSE handling, session tracking, history load.
 *
 * During streaming, message updates are buffered in a ref and flushed to
 * React state at most once per animation frame, so per-token events do not
 * trigger per-token re-renders.
 */
export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastDeps, setLastDeps] = useState<Deps | null>(null)
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const sessionIdRef = useRef<string | null>(null)
  const messagesRef = useRef<ChatMessage[]>([])
  const flushHandleRef = useRef<number | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const streamingRef = useRef(false)
  // Monotonic token for "who owns the message list next". Each user action
  // that replaces the messages (loadSession, startNewChat, send) bumps it;
  // a session load that resolves after a newer action is stale and must be
  // discarded — last click wins.
  const loadSeqRef = useRef(0)

  const flushMessages = useCallback(() => {
    flushHandleRef.current = null
    setMessages([...messagesRef.current])
  }, [])

  const scheduleFlush = useCallback(() => {
    if (flushHandleRef.current === null) {
      flushHandleRef.current = requestAnimationFrame(flushMessages)
    }
  }, [flushMessages])

  useEffect(
    () => () => {
      if (flushHandleRef.current !== null) cancelAnimationFrame(flushHandleRef.current)
      // Unmount aborts the in-flight stream so its callbacks cannot touch
      // state (or the network) after the component is gone.
      abortRef.current?.abort()
    },
    [],
  )

  const replaceMessages = useCallback(
    (next: ChatMessage[]) => {
      messagesRef.current = next
      flushMessages()
    },
    [flushMessages],
  )

  const patchLastMessage = useCallback(
    (patch: Partial<ChatMessage>) => {
      const history = messagesRef.current
      const index = history.length - 1
      history[index] = { ...history[index], ...patch }
      scheduleFlush()
    },
    [scheduleFlush],
  )

  const send = useCallback(
    async (text: string) => {
      const message = text.trim()
      // Guard on the ref, not the state: a second send while streaming
      // (e.g. a suggested prompt clicked mid-answer) would interleave two
      // streams into one message list.
      if (!message || streamingRef.current) return
      // Invalidate any session load still in flight: it must not splice
      // its stored history over the exchange this send starts.
      loadSeqRef.current += 1
      streamingRef.current = true
      setError(null)
      setStreaming(true)
      replaceMessages([
        ...messagesRef.current,
        { role: "user", content: message, citations: [] },
        { role: "assistant", content: "", citations: [] },
      ])
      const collected: StreamCollector = { assistantText: "", citations: [] }
      const controller = new AbortController()
      abortRef.current = controller
      try {
        await streamChat(
          message,
          sessionIdRef.current,
          (event) =>
            applyStreamEvent(event, collected, {
              onSession: (sessionId) => {
                sessionIdRef.current = sessionId
                setActiveSessionId(sessionId)
              },
              onDelta: () =>
                patchLastMessage({
                  content: collected.assistantText,
                  citations: [...collected.citations],
                }),
              onDeps: setLastDeps,
            }),
          controller.signal,
        )
      } catch (error) {
        // A user-initiated stop is not an error; keep the partial answer.
        if (!isAbortError(error)) {
          setError(CHAT_ERROR_MESSAGE)
          dropEmptyAssistantPlaceholder(messagesRef)
        }
      } finally {
        streamingRef.current = false
        abortRef.current = null
        setStreaming(false)
        flushMessages()
      }
    },
    [flushMessages, patchLastMessage, replaceMessages],
  )

  /**
   * Abort the in-flight stream (if any). Switching sessions, starting a new
   * chat, unmounting, and the Stop button all funnel through here: a stream
   * left running would splice its deltas into the newly loaded history.
   */
  const abortActiveStream = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  /** Abort the in-flight stream; the partial answer (if any) is kept. */
  const stop = useCallback(() => {
    abortActiveStream()
  }, [abortActiveStream])

  const startNewChat = useCallback(() => {
    abortActiveStream()
    // A session load that resolves after this reset would repopulate the
    // just-cleared chat; invalidate it.
    loadSeqRef.current += 1
    sessionIdRef.current = null
    setActiveSessionId(null)
    setError(null)
    setLastDeps(null)
    replaceMessages([])
  }, [abortActiveStream, replaceMessages])

  const loadSession = useCallback(
    async (sessionId: string) => {
      abortActiveStream()
      const seq = ++loadSeqRef.current
      try {
        const session = await fetchSession(sessionId)
        // A newer loadSession/startNewChat/send won the race: this response
        // is stale and would render the wrong session's messages.
        if (seq !== loadSeqRef.current) return
        sessionIdRef.current = sessionId
        setActiveSessionId(sessionId)
        setError(null)
        setLastDeps(null)
        replaceMessages(
          session.messages.map((message) => ({
            role: message.role,
            content: message.content,
            citations: message.citations ?? [],
          })),
        )
      } catch {
        if (seq !== loadSeqRef.current) return
        setError(CHAT_ERROR_MESSAGE)
      }
    },
    [abortActiveStream, replaceMessages],
  )

  return {
    messages,
    streaming,
    error,
    lastDeps,
    activeSessionId,
    send,
    stop,
    startNewChat,
    loadSession,
  }
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError"
}

function applyStreamEvent(
  event: ChatEvent,
  collected: StreamCollector,
  callbacks: {
    onSession: (sessionId: string) => void
    onDelta: () => void
    onDeps: (deps: Deps) => void
  },
): void {
  if (event.type === "session") {
    callbacks.onSession(event.session_id)
  } else if (event.type === "delta") {
    collected.assistantText += event.text
    callbacks.onDelta()
  } else if (event.type === "citations") {
    collected.citations = [...collected.citations, ...event.citations]
    callbacks.onDelta()
  } else if (event.type === "done") {
    callbacks.onDeps(event.deps)
  }
}

function dropEmptyAssistantPlaceholder(messagesRef: { current: ChatMessage[] }): void {
  const history = messagesRef.current
  const last = history[history.length - 1]
  if (last && last.role === "assistant" && last.content === "") {
    messagesRef.current = history.slice(0, -1)
  }
}

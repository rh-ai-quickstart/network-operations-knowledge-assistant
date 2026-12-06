import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useChat } from "./useChat"

const ENCODER = new TextEncoder()

let capturedSignal: AbortSignal | null | undefined

/** SSE chat stream that stays open until the request's signal aborts. */
function neverEndingChatStream(): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(ENCODER.encode('data: {"type":"session","session_id":"s1"}\n\n'))
      controller.enqueue(ENCODER.encode('data: {"type":"delta","text":"partial answer"}\n\n'))
      capturedSignal?.addEventListener("abort", () =>
        controller.error(new DOMException("Aborted", "AbortError")),
      )
      // deliberately never closed
    },
  })
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  })
}

function jsonResponse(body: object): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

function stubFetchWithStoredSession() {
  return vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith("/api/sessions/s2")) {
      return jsonResponse({
        session_id: "s2",
        messages: [
          { role: "user", content: "stored question" },
          {
            role: "assistant",
            content: "stored answer",
            citations: [
              { file_id: "f1", filename: "bgp-flap-recovery.md", quote: "stored quote" },
            ],
          },
        ],
      })
    }
    capturedSignal = init?.signal
    return neverEndingChatStream()
  })
}

async function startStreamingSend() {
  const rendered = renderHook(() => useChat())
  const sendPromise = rendered.result.current.send("hello")
  await waitFor(() => expect(rendered.result.current.streaming).toBe(true))
  await waitFor(() =>
    expect(rendered.result.current.messages.at(-1)?.content).toBe("partial answer"),
  )
  return { rendered, sendPromise }
}

afterEach(() => {
  vi.unstubAllGlobals()
  capturedSignal = undefined
})

describe("useChat stream aborts", () => {
  it("aborts the in-flight stream on startNewChat and clears the chat", async () => {
    vi.stubGlobal("fetch", stubFetchWithStoredSession())
    const { rendered, sendPromise } = await startStreamingSend()

    act(() => rendered.result.current.startNewChat())

    await waitFor(() => expect(capturedSignal?.aborted).toBe(true))
    // Await the settled send inside act so its final state updates flush.
    await act(async () => {
      await sendPromise
    })
    expect(rendered.result.current.streaming).toBe(false)
    expect(rendered.result.current.messages).toEqual([])
    expect(rendered.result.current.activeSessionId).toBeNull()
  })

  it("aborts the in-flight stream on loadSession and keeps the loaded citations", async () => {
    vi.stubGlobal("fetch", stubFetchWithStoredSession())
    const { rendered, sendPromise } = await startStreamingSend()

    await act(async () => {
      await rendered.result.current.loadSession("s2")
    })

    await waitFor(() => expect(capturedSignal?.aborted).toBe(true))
    await act(async () => {
      await sendPromise
    })
    expect(rendered.result.current.activeSessionId).toBe("s2")
    expect(rendered.result.current.messages).toEqual([
      { role: "user", content: "stored question", citations: [] },
      {
        role: "assistant",
        content: "stored answer",
        citations: [
          { file_id: "f1", filename: "bgp-flap-recovery.md", quote: "stored quote" },
        ],
      },
    ])
  })

  it("aborts the in-flight stream on unmount", async () => {
    vi.stubGlobal("fetch", stubFetchWithStoredSession())
    const { rendered, sendPromise } = await startStreamingSend()

    rendered.unmount()

    expect(capturedSignal?.aborted).toBe(true)
    await act(async () => {
      await sendPromise
    })
  })
})

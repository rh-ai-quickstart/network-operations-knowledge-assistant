import { afterEach, describe, expect, it, vi } from "vitest"
import { type ChatEvent, parseSseStream, streamChat } from "./api"

function byteStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk))
      }
      controller.close()
    },
  })
}

function sseResponse(events: object[]): Response {
  const body = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("")
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("parseSseStream", () => {
  it("parses complete frames", async () => {
    const events: ChatEvent[] = []
    for await (const event of parseSseStream(
      byteStream([
        'data: {"type":"delta","text":"Hello "}\n\ndata: {"type":"done","model":"m","deps":{"status":"ok"}}\n\n',
      ]),
    )) {
      events.push(event)
    }
    expect(events).toEqual([
      { type: "delta", text: "Hello " },
      { type: "done", model: "m", deps: { status: "ok" } },
    ])
  })

  it("buffers frames split across reads", async () => {
    const events: ChatEvent[] = []
    for await (const event of parseSseStream(
      byteStream([
        'data: {"type":"delta","text":"Hel',
        'lo"}\n\ndata: {"type":"delta","text":"!"}\n\n',
      ]),
    )) {
      events.push(event)
    }
    expect(events).toEqual([
      { type: "delta", text: "Hello" },
      { type: "delta", text: "!" },
    ])
  })

  it("ignores non-data lines", async () => {
    const events: ChatEvent[] = []
    for await (const event of parseSseStream(byteStream(["event: message\ndata: 1\n\n"]))) {
      events.push(event)
    }
    expect(events).toHaveLength(1)
  })
})

describe("streamChat", () => {
  it("emits events to the callback and posts the message", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      sseResponse([
        { type: "session", session_id: "s1" },
        { type: "delta", text: "Check the transport path." },
        { type: "done", model: "m", deps: { status: "ok" } },
      ]),
    )
    vi.stubGlobal("fetch", fetchMock)

    const events: ChatEvent[] = []
    await streamChat("BGP flapping?", null, (event) => events.push(event))

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/chat",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ message: "BGP flapping?", session_id: null }),
      }),
    )
    expect(events.map((event) => event.type)).toEqual(["session", "delta", "done"])
  })

  it("throws on a non-OK response", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("nope", { status: 502 })))
    await expect(streamChat("q?", null, () => {})).rejects.toThrow("chat request failed: 502")
  })

  it("resolves on the done event even when the connection stays open", async () => {
    // Regression: the composer must unlock when `done` arrives, not when the
    // connection closes — a lingering proxy/keepalive must not keep the UI
    // in streaming state after the answer finished.
    const encoder = new TextEncoder()
    const neverClosing = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"type":"delta","text":"partial answer"}\n\n'))
        controller.enqueue(
          encoder.encode('data: {"type":"done","model":"m","deps":{"status":"ok"}}\n\n'),
        )
        // deliberately never closed
      },
    })
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(neverClosing, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      ),
    )

    const events: ChatEvent[] = []
    await streamChat("q?", null, (event) => events.push(event))

    expect(events.map((event) => event.type)).toEqual(["delta", "done"])
  })
})

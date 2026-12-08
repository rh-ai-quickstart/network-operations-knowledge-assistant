import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChatView } from "./ChatView"

const MESSAGE_PLACEHOLDER = "Ask about an alarm, runbook, or procedure…"

function sseResponse(events: object[]): Response {
  const body = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("")
  return new Response(body, {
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

function stubFetch(chatEvents: object[], checks: Record<string, boolean> = { ogx: true }) {
  return vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith("/ready")) return jsonResponse({ status: "ready", checks })
    if (url.endsWith("/api/sessions")) return jsonResponse([])
    if (init?.method === "DELETE") return jsonResponse({ status: "deleted" })
    return sseResponse(chatEvents)
  })
}

const STORED_SESSION = {
  session_id: "s1",
  messages: [
    { role: "user", content: "first question" },
    {
      role: "assistant",
      content: "stored answer",
      citations: [{ file_id: "f1", filename: "bgp-flap-recovery.md", quote: "stored quote" }],
    },
  ],
}

/** Fetch stub with one stored session (s1) in the history list. */
function stubFetchWithSession() {
  return vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith("/ready")) return jsonResponse({ status: "ready", checks: { ogx: true } })
    if (url.endsWith("/api/sessions/s1")) return jsonResponse(STORED_SESSION)
    if (url.endsWith("/api/sessions"))
      return jsonResponse([
        { id: "s1", preview: "first question", created_at: 1, message_count: 2 },
      ])
    if (init?.method === "DELETE") return jsonResponse({ status: "deleted" })
    return sseResponse([])
  })
}

function renderChatView() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <ChatView />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("ChatView", () => {
  it("shows suggested prompts before the first message", async () => {
    vi.stubGlobal("fetch", stubFetch([]))
    renderChatView()

    await screen.findByText("Alarm triage")
    expect(screen.getByText("Runbook lookup")).toBeInTheDocument()
  })

  it("streams an answer with its citation", async () => {
    vi.stubGlobal(
      "fetch",
      stubFetch([
        { type: "session", session_id: "s1" },
        { type: "delta", text: "Check the transport path first." },
        {
          type: "citations",
          citations: [
            {
              file_id: "f1",
              filename: "bgp-flap-recovery.md",
              quote: "check the link",
              score: 0.87,
            },
          ],
        },
        { type: "done", model: "gpt-oss-20b", deps: { status: "ok" } },
      ]),
    )
    renderChatView()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "BGP session is flapping")
    await user.click(screen.getByRole("button", { name: "Send" }))

    await screen.findByText("Check the transport path first.")
    expect(screen.getByText("bgp-flap-recovery.md")).toBeInTheDocument()
    expect(screen.getByText("Backend: ready")).toBeInTheDocument()

    // Citations collapse to the source filename; clicking reveals the
    // retrieved passage (demo-script interaction). The collapsed content
    // stays mounted but hidden.
    expect(screen.getByText("check the link")).not.toBeVisible()
    await user.click(screen.getByRole("button", { name: "bgp-flap-recovery.md" }))
    await waitFor(() => expect(screen.getByText("check the link")).toBeVisible())
  })

  it("re-indexes inline citation anchors to match the numbered cards", async () => {
    // One file cited with two quotes plus a second file: the BFF numbers
    // inline anchors per file ([1]=file-a, [2]=file-b) while the cards are
    // numbered per (file_id, quote) — 1, 2, 3. The rendered anchor for
    // file-b must read [3], pointing at card 3.
    vi.stubGlobal(
      "fetch",
      stubFetch([
        { type: "session", session_id: "s1" },
        { type: "delta", text: "Check [1] first and [2] for transport." },
        {
          type: "citations",
          citations: [
            { file_id: "file-a", filename: "bgp-flap-recovery.md", quote: "quote A1", score: 0.9 },
            { file_id: "file-a", filename: "bgp-flap-recovery.md", quote: "quote A2", score: 0.8 },
            { file_id: "file-b", filename: "amf-registration.md", quote: "quote B1", score: 0.7 },
          ],
        },
        { type: "done", model: "gpt-oss-20b", deps: { status: "ok" } },
      ]),
    )
    renderChatView()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "BGP session is flapping")
    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() =>
      expect(
        screen.getByText(
          (_, element) =>
            element?.tagName === "P" &&
            element.textContent === "Check [1] first and [3] for transport.",
        ),
      ).toBeInTheDocument(),
    )
    // Three cards, numbered per (file_id, quote).
    expect(screen.getAllByText(/relevance /)).toHaveLength(3)
  })

  it("shows a degraded alert when the done event carries degraded deps", async () => {
    vi.stubGlobal(
      "fetch",
      stubFetch([
        { type: "session", session_id: "s1" },
        { type: "delta", text: "fallback reply" },
        { type: "done", model: null, deps: { status: "degraded", unavailable: ["model"] } },
      ]),
    )
    renderChatView()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "anything")
    await user.click(screen.getByRole("button", { name: "Send" }))

    await screen.findByText(/Degraded mode/)
    await screen.findByText(/Unavailable: model/)
  })

  it("shows an error when the chat request fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url.endsWith("/ready")) return jsonResponse({ status: "ready", checks: { ogx: true } })
        if (url.endsWith("/api/sessions")) return jsonResponse([])
        return new Response("boom", { status: 502 })
      }),
    )
    renderChatView()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "anything")
    await user.click(screen.getByRole("button", { name: "Send" }))

    await screen.findByText(/Failed to reach the assistant/)
  })

  it("unlocks the composer on the done event even if the connection stays open", async () => {
    // Regression: a lingering SSE connection used to keep `streaming` true
    // forever — send button disabled, Enter dead, only suggested prompts
    // usable. The done event, not the connection close, must end the stream.
    const encoder = new TextEncoder()
    // A fresh never-closing stream per chat request (a ReadableStream is
    // single-use): sends the full event sequence but never closes.
    const neverClosing = () =>
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode('data: {"type":"session","session_id":"s1"}\n\n'))
          controller.enqueue(encoder.encode('data: {"type":"delta","text":"full answer"}\n\n'))
          controller.enqueue(
            encoder.encode('data: {"type":"done","model":"m","deps":{"status":"ok"}}\n\n'),
          )
          // deliberately never closed
        },
      })
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        if (url.endsWith("/ready")) return jsonResponse({ status: "ready", checks: { ogx: true } })
        if (url.endsWith("/api/sessions")) return jsonResponse([])
        if (init?.method === "DELETE") return jsonResponse({ status: "deleted" })
        return new Response(neverClosing(), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        })
      }),
    )
    renderChatView()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "first question")
    await user.click(screen.getByRole("button", { name: "Send" }))

    await screen.findByText("full answer")
    // Composer must accept a follow-up: type and send again.
    await user.type(screen.getByLabelText(MESSAGE_PLACEHOLDER), "follow up")
    const sendButton = screen.getByRole("button", { name: "Send" }) as HTMLButtonElement
    expect(sendButton).toBeEnabled()
    await user.click(sendButton)
    await screen.findByText("follow up")
  })

  it("issues exactly one DELETE per session removal and resets the active chat", async () => {
    // Regression: the delete handler used to call two DELETEs (the sessions
    // mutation and the chat hook's removeSession) — the second 404'd and
    // skipped the startNewChat reset.
    const fetchMock = stubFetchWithSession()
    vi.stubGlobal("fetch", fetchMock)
    renderChatView()

    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Chat history drawer" }))
    // Load s1 so it is the active conversation, then delete it.
    await user.click(screen.getByText("first question"))
    await screen.findByText("stored answer")

    // The kebab renders as a menuitem toggle, not a plain button.
    await user.click(screen.getByRole("menuitem", { name: "Conversation options" }))
    await user.click(screen.getByText("Delete"))

    const deleteCalls = fetchMock.mock.calls.filter(
      (call) => (call[1] as RequestInit | undefined)?.method === "DELETE",
    )
    expect(deleteCalls).toHaveLength(1)
    expect(String(deleteCalls[0][0])).toBe("/api/sessions/s1")
    // Removing the active session starts a new chat: the welcome prompts
    // return and the stored messages are gone.
    await screen.findByText("Alarm triage")
    expect(screen.queryByText("stored answer")).not.toBeInTheDocument()
  })
})

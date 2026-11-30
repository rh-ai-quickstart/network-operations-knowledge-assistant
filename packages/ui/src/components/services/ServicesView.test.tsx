import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ServicesView } from "./ServicesView"

function statusResponse(body: object): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

function renderServicesView() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <ServicesView />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("ServicesView", () => {
  it("renders the workflow diagram and a card per service", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async () =>
        statusResponse({
          status: "degraded",
          services: [
            { name: "bff", status: "up", latency_ms: 1, detail: "responding" },
            { name: "ogx", status: "up", latency_ms: 12, detail: "HTTP 200" },
            { name: "model", status: "down", latency_ms: null, detail: "connection refused" },
            { name: "vector-store", status: "up", latency_ms: null, detail: "store exists" },
            { name: "s4", status: "up", latency_ms: 5, detail: "HTTP 200" },
            { name: "mlflow", status: "unknown", latency_ms: null, detail: "not configured" },
          ],
          unavailable: ["model"],
          checked_at: 1234.5,
        }),
      ),
    )
    renderServicesView()

    await screen.findByText("BFF — chat API")
    expect(screen.getByText("OGX — RAG engine")).toBeInTheDocument()
    expect(screen.getByText("MLflow — model registry")).toBeInTheDocument()
    expect(screen.getByLabelText(/Architecture workflow/)).toBeInTheDocument()

    const downBadges = screen.getAllByText("Down")
    expect(downBadges).toHaveLength(1)
    expect(screen.getByText(/Degraded stack/)).toBeInTheDocument()
    expect(screen.getByText(/Unavailable: model/)).toBeInTheDocument()
  })

  it("shows an error alert when the status endpoint fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async () => new Response("boom", { status: 502 })),
    )
    renderServicesView()

    // the status hook retries once (1s backoff) before surfacing the error
    expect(
      await screen.findByText(/Could not load service statuses/, {}, { timeout: 4000 }),
    ).toBeInTheDocument()
  })
})

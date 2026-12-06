import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { RouterProvider } from "@tanstack/react-router"
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { router } from "./router"
// Self-hosted Red Hat fonts (the weights/styles the UI uses) so the bundle
// makes no external requests — disconnected/air-gapped clusters would
// otherwise fall back to system fonts (or hang on blocked font CDNs).
import "@fontsource/red-hat-display/400.css"
import "@fontsource/red-hat-display/500.css"
import "@fontsource/red-hat-display/600.css"
import "@fontsource/red-hat-text/400.css"
import "@fontsource/red-hat-text/500.css"
import "@fontsource/red-hat-text/400-italic.css"
import "@fontsource/red-hat-mono/400.css"
import "@fontsource/red-hat-mono/500.css"
import "@patternfly/react-core/dist/styles/base.css"
import "@patternfly/chatbot/dist/css/main.css"
import "./styles.css"

const queryClient = new QueryClient()

const rootElement = document.getElementById("root")
if (!rootElement) throw new Error("missing #root element")

createRoot(rootElement).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
)

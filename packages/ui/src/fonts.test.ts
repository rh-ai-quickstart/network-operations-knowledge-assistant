/// <reference types="node" />
import { readFileSync } from "node:fs"
import { join } from "node:path"
import { describe, expect, it } from "vitest"

/**
 * The UI must not load fonts (or anything else) from the public internet:
 * disconnected/air-gapped OpenShift clusters would block the request and
 * fall back to system fonts. Fonts are self-hosted via @fontsource imports
 * in main.tsx, which Vite bundles same-origin.
 */
describe("self-hosted fonts", () => {
  it("index.html references no external origins", () => {
    // vitest runs with the package directory as cwd.
    const html = readFileSync(join(process.cwd(), "index.html"), "utf8")
    const externalRefs = [...html.matchAll(/(?:href|src)="(https?:)?\/\//g)]
    expect(externalRefs).toEqual([])
  })
})

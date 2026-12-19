import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./src/worker.ts" with { type: "cf-worker" };

export default defineConfig({
  worker: {
    name: "todoendatos-web",
    entrypoint,
    compatibilityDate: "2026-12-19",
    compatibilityFlags: ["nodejs_compat"],
    domains: ["todoendatos.com"],
    previewUrls: true,
    assets: {
      htmlHandling: "auto-trailing-slash",
      notFoundHandling: "404-page",
      runWorkerFirst: ["/api/*"],
    },
    env: {
      ASSETS: bindings.assets(),
    },
    observability: {
      enabled: true,
      logs: { enabled: true },
      traces: { enabled: true, headSamplingRate: 0.05 },
      issues: { enabled: true },
    },
  },
});

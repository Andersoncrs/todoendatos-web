import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { cloudflare } from "@cloudflare/vite-plugin";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

// Fallback for Linux distro Node.js builds (e.g. Ubuntu/Debian DFSG) compiled
// without built-in TypeScript stripping (node_use_amaro=false). No-op on
// official Node.js >=22.18 runtimes.
if (!process.features.typescript) {
  const { transformSync } = await import("rolldown/utils");
  registerHooks({
    load(url, context, nextLoad) {
      if (url.startsWith("file://") && !url.includes("/node_modules/")) {
        const parsed = new URL(url);
        if (parsed.pathname.endsWith(".ts") || parsed.pathname.endsWith(".mts")) {
          const source = readFileSync(fileURLToPath(parsed), "utf8");
          const { code } = transformSync(parsed.pathname, source);
          return {
            format: "module",
            source: code,
            shortCircuit: true,
          };
        }
      }
      return nextLoad(url, context);
    },
  });
}

const rootDir = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  plugins: [tailwindcss(), cloudflare()],
  environments: {
    client: {
      build: {
        rollupOptions: {
          input: {
            main: resolve(rootDir, "index.html"),
            notFound: resolve(rootDir, "404.html"),
            lenet5: resolve(rootDir, "lenet-5/index.html"),
          },
        },
      },
    },
    ssr: {
      build: {
        sourcemap: true,
      },
    },
  },
});

# todoendatos.com

Portafolio y laboratorio interactivo de **Ciencia de Datos, Machine Learning y Deep Learning**, desplegado en **Cloudflare Workers con Static Assets** y automatizado mediante **GitHub + Cloudflare Workers Builds**.

## Stack Técnico

- **Runtime y despliegue**: Cloudflare Workers con Static Assets (`cf` CLI + `cloudflare.config.ts`)
- **Frontend**: Vite 8 + TypeScript + Tailwind CSS v4 (`@tailwindcss/vite`) + `@cloudflare/vite-plugin` v2
- **Tipografías**: `Plus Jakarta Sans Variable` y `JetBrains Mono Variable` autoalojadas (`@fontsource-variable/*`)
- **Observabilidad**:
  - Cloudflare Workers Logs, Traces (`5%`) e Issues
  - Umami Analytics mediante el Worker existente `unami` en `/stats/*`

## Desarrollo Local

```bash
npm install
npm run dev          # Inicia servidor local (cf dev / Vite)
npm run typecheck    # Verificación estricta de TypeScript
npm run build        # Compilación de producción (cf build)
npm run deploy:dry   # Validación completa del despliegue sin publicar
```

## Estructura del Proyecto

- `cloudflare.config.ts`: Configuración tipada del Worker, Static Assets (`runWorkerFirst: ["/api/*"]`, `notFoundHandling: "404-page"`) y observabilidad.
- `src/worker.ts`: Entrypoint del Worker (`/api/health` y futuros endpoints de modelos/datos; los activos estáticos se sirven directo desde el edge sin invocar el Worker).
- `src/scripts/neural-canvas.ts`: Animación Canvas de red neuronal con ola de predicción única, pausa en segundo plano y soporte `prefers-reduced-motion`.
- `src/data/projects.ts`: Catálogo tipado escalable para futuras prácticas interactivas.
- `public/`: Activos de branding optimizados, favicons, imagen Open Graph, `robots.txt`, `sitemap.xml` y cabeceras HTTP (`_headers`).

## Despliegue Automático (Cloudflare Workers Builds)

Cada `git push` a la rama `main` dispara automáticamente **Workers Builds**:

- **Build command**: `npx cf build`
- **Deploy command**: `npx cf deploy --prebuilt`
- **Preview command** (otras ramas / PRs): `npx cf previews deploy`

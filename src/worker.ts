export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/health") {
      const timestamp = new Date().toISOString();
      const payload = {
        status: "ok",
        service: "todoendatos",
        timestamp,
      };

      console.log(
        JSON.stringify({
          level: "info",
          event: "healthcheck",
          service: "todoendatos",
          method: request.method,
          path: url.pathname,
          status: 200,
          timestamp,
        }),
      );

      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;

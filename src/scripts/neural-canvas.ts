interface NeuralEdge {
  from: NeuralNode;
  to: NeuralNode;
}

interface NeuralNode {
  layer: number;
  x: number;
  y: number;
  outgoing: NeuralEdge[];
}

type WaveState = "sweeping" | "confirming" | "pausing";

const INTENSITY = 1.24;
const MOBILE_BREAKPOINT = 640;
const MOBILE_TOPOLOGY: readonly number[] = [3, 4, 5, 4, 3];
const DESKTOP_TOPOLOGY: readonly number[] = [4, 5, 6, 6, 5, 5, 4];
const RESIZE_DEBOUNCE_MS = 160;
const MOBILE_HEIGHT_JITTER_THRESHOLD = 100;

function gaussian(dist: number, sigma: number): number {
  return Math.exp(-(dist * dist) / (2 * sigma * sigma));
}

function shuffled<T>(items: readonly T[]): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const current = copy[i];
    const swap = copy[j];
    if (current !== undefined && swap !== undefined) {
      copy[i] = swap;
      copy[j] = current;
    }
  }
  return copy;
}

export function initNeuralCanvas(canvasId: string): () => void {
  const element = document.getElementById(canvasId);
  if (!(element instanceof HTMLCanvasElement)) {
    return () => {};
  }

  const context = element.getContext("2d");
  if (!context) {
    return () => {};
  }

  const canvas = element;
  const ctx = context;

  let width = 0;
  let height = 0;
  let lastBuiltWidth = 0;
  let lastBuiltHeight = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  let layers: NeuralNode[][] = [];
  let allEdges: NeuralEdge[] = [];

  let activeNodes = new Set<NeuralNode>();
  let activeEdges: NeuralEdge[] = [];
  let winnerNode: NeuralNode | null = null;

  let waveState: WaveState = "sweeping";
  let waveX = 0;
  let stateTimer = 0;
  let lastTimestamp = 0;
  let rafId: number | null = null;
  let resizeTimer: number | null = null;

  const reducedMotionQuery = window.matchMedia(
    "(prefers-reduced-motion: reduce)",
  );
  let prefersReducedMotion = reducedMotionQuery.matches;

  function buildNetwork(): void {
    layers = [];
    allEdges = [];

    const topology =
      width < MOBILE_BREAKPOINT ? MOBILE_TOPOLOGY : DESKTOP_TOPOLOGY;
    const numLayers = topology.length;

    const padX = Math.max(36, width * 0.06);
    const usableW = Math.max(1, width - padX * 2);
    const padY = Math.max(84, height * 0.12);
    const usableH = Math.max(1, height - padY * 2);

    for (let l = 0; l < numLayers; l++) {
      const count = topology[l] ?? 3;
      const baseX = padX + (usableW / Math.max(1, numLayers - 1)) * l;
      const stepY = usableH / (count - 1 || 1);
      const layerNodes: NeuralNode[] = [];

      for (let i = 0; i < count; i++) {
        const jitterY = (Math.random() - 0.5) * stepY * 0.22;
        const jitterX = (Math.random() - 0.5) * (usableW / numLayers) * 0.07;
        layerNodes.push({
          layer: l,
          x: baseX + jitterX,
          y: padY + stepY * i + jitterY,
          outgoing: [],
        });
      }
      layers.push(layerNodes);
    }

    // Conectar cada nodo con 3 vecinos cercanos de la capa siguiente
    for (let l = 0; l < numLayers - 1; l++) {
      const curr = layers[l];
      const next = layers[l + 1];
      if (!curr || !next) continue;

      for (const node of curr) {
        const sorted = [...next].sort(
          (a, b) => Math.abs(a.y - node.y) - Math.abs(b.y - node.y),
        );
        const kCount = Math.min(next.length, 3);
        for (let k = 0; k < kCount; k++) {
          const target = sorted[k];
          if (!target) continue;
          const edge: NeuralEdge = { from: node, to: target };
          allEdges.push(edge);
          node.outgoing.push(edge);
        }
      }
    }
  }

  function launchPredictionWave(): void {
    const firstLayer = layers[0];
    const lastLayer = layers[layers.length - 1];
    if (!firstLayer || !lastLayer || layers.length < 2) return;

    const numLayers = layers.length;
    activeNodes = new Set<NeuralNode>();
    activeEdges = [];
    winnerNode = null;

    // 2 nodos de entrada aleatorios
    let currentActive = shuffled(firstLayer).slice(
      0,
      Math.min(2, firstLayer.length),
    );
    for (const node of currentActive) {
      activeNodes.add(node);
    }

    // Propagación coherente por capas ocultas
    for (let l = 0; l < numLayers - 2; l++) {
      const nextCandidates = new Map<NeuralNode, NeuralEdge[]>();
      for (const node of currentActive) {
        for (const edge of node.outgoing) {
          const existing = nextCandidates.get(edge.to);
          if (existing) {
            existing.push(edge);
          } else {
            nextCandidates.set(edge.to, [edge]);
          }
        }
      }

      const candidateNodes = shuffled(Array.from(nextCandidates.keys()));
      const keepCount = Math.min(candidateNodes.length, l % 2 === 0 ? 3 : 2);
      const selectedNext = candidateNodes.slice(0, keepCount);

      for (const targetNode of selectedNext) {
        activeNodes.add(targetNode);
        const edges = nextCandidates.get(targetNode);
        if (edges) {
          for (const edge of edges) {
            activeEdges.push(edge);
          }
        }
      }

      if (selectedNext.length > 0) {
        currentActive = selectedNext;
      }
    }

    // Convergencia hacia 1 nodo ganador en la capa de salida
    const outputCandidates = new Map<NeuralNode, NeuralEdge[]>();
    for (const node of currentActive) {
      for (const edge of node.outgoing) {
        const existing = outputCandidates.get(edge.to);
        if (existing) {
          existing.push(edge);
        } else {
          outputCandidates.set(edge.to, [edge]);
        }
      }
    }

    const outNodes = Array.from(outputCandidates.keys());
    const fallbackOutput = lastLayer[0] ?? null;
    winnerNode =
      outNodes.length > 0
        ? (outNodes[Math.floor(Math.random() * outNodes.length)] ??
          fallbackOutput)
        : fallbackOutput;

    if (winnerNode) {
      activeNodes.add(winnerNode);
      const winnerEdges = outputCandidates.get(winnerNode);
      if (winnerEdges && winnerEdges.length > 0) {
        for (const edge of winnerEdges) {
          activeEdges.push(edge);
        }
      } else if (currentActive[0]) {
        activeEdges.push({ from: currentActive[0], to: winnerNode });
      }
    }

    waveState = "sweeping";
    waveX = -width * 0.14;
    stateTimer = 0;
  }

  function renderFrame(
    sigma: number,
    confirmGlow: number,
    isStaticPreview: boolean,
  ): void {
    ctx.clearRect(0, 0, width, height);

    // 1. Esqueleto base muy discreto
    ctx.lineWidth = 1;
    ctx.strokeStyle = `rgba(24, 188, 156, ${0.065 * INTENSITY})`;
    ctx.beginPath();
    for (let i = 0; i < allEdges.length; i++) {
      const e = allEdges[i];
      if (!e) continue;
      ctx.moveTo(e.from.x, e.from.y);
      ctx.lineTo(e.to.x, e.to.y);
    }
    ctx.stroke();

    ctx.fillStyle = `rgba(159, 179, 200, ${0.18 * INTENSITY})`;
    for (let l = 0; l < layers.length; l++) {
      const layer = layers[l];
      if (!layer) continue;
      for (let i = 0; i < layer.length; i++) {
        const node = layer[i];
        if (!node) continue;
        ctx.beginPath();
        ctx.arc(node.x, node.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2. Sinapsis activas iluminadas por gradiente continuo al paso de la ola
    if (isStaticPreview || waveState !== "pausing") {
      for (let i = 0; i < activeEdges.length; i++) {
        const e = activeEdges[i];
        if (!e) continue;

        const aFrom = isStaticPreview
          ? 0.48
          : gaussian(e.from.x - waveX, sigma);
        const aMid = isStaticPreview
          ? 0.62
          : gaussian((e.from.x + e.to.x) * 0.5 - waveX, sigma);
        const aTo = isStaticPreview ? 0.48 : gaussian(e.to.x - waveX, sigma);
        const peak = Math.max(aFrom, aMid, aTo);
        if (peak < 0.03) continue;

        const grad = ctx.createLinearGradient(
          e.from.x,
          e.from.y,
          e.to.x,
          e.to.y,
        );
        grad.addColorStop(
          0,
          `rgba(24, 188, 156, ${Math.min(0.85, aFrom * 0.58 * INTENSITY)})`,
        );
        grad.addColorStop(
          0.5,
          `rgba(46, 230, 197, ${Math.min(0.92, aMid * 0.72 * INTENSITY)})`,
        );
        grad.addColorStop(
          1,
          `rgba(24, 188, 156, ${Math.min(0.85, aTo * 0.58 * INTENSITY)})`,
        );

        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.4 + peak * 1.4;
        ctx.beginPath();
        ctx.moveTo(e.from.x, e.from.y);
        ctx.lineTo(e.to.x, e.to.y);
        ctx.stroke();
      }

      // 3. Nodos activos con resplandor radial suave y anillo expansivo
      activeNodes.forEach((node) => {
        let act = isStaticPreview
          ? node === winnerNode
            ? 0.85
            : 0.55
          : gaussian(node.x - waveX, sigma * 0.85);

        if (!isStaticPreview && node === winnerNode && waveState === "confirming") {
          act = Math.max(act, confirmGlow * 0.95);
        }
        if (act < 0.04) return;

        const haloR = 12 + act * 18;
        const halo = ctx.createRadialGradient(
          node.x,
          node.y,
          1,
          node.x,
          node.y,
          haloR,
        );
        halo.addColorStop(
          0,
          `rgba(46, 230, 197, ${Math.min(0.65, act * 0.44 * INTENSITY)})`,
        );
        halo.addColorStop(1, "rgba(24, 188, 156, 0)");
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(node.x, node.y, haloR, 0, Math.PI * 2);
        ctx.fill();

        if (act > 0.25) {
          const isWinnerConfirm =
            node === winnerNode &&
            (isStaticPreview || waveState === "confirming");
          const ringR = 5 + (1 - act) * 14 + (isWinnerConfirm ? 6 : 0);
          ctx.strokeStyle = `rgba(46, 230, 197, ${Math.min(0.55, act * 0.35 * INTENSITY)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(node.x, node.y, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = `rgba(46, 230, 197, ${Math.min(0.98, (0.35 + act * 0.65) * INTENSITY)})`;
        ctx.beginPath();
        ctx.arc(node.x, node.y, 2.5 + act * 2.1, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  function stopLoop(): void {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    lastTimestamp = 0;
  }

  function animateWave(timestamp: number): void {
    if (document.hidden || prefersReducedMotion) {
      stopLoop();
      return;
    }

    if (!lastTimestamp) {
      lastTimestamp = timestamp;
    }
    const dt = Math.min((timestamp - lastTimestamp) / 1000, 0.05);
    lastTimestamp = timestamp;

    const sigma = Math.max(100, width * 0.115);
    const lastLayer = layers[layers.length - 1];
    const lastLayerX = lastLayer?.[0]?.x ?? width;
    let confirmGlow = 0;

    if (waveState === "sweeping") {
      const sweepSpeed = Math.max(230, width * 0.28);
      waveX += sweepSpeed * dt;
      if (waveX >= lastLayerX + sigma * 0.35) {
        waveState = "confirming";
        stateTimer = 0;
      }
    } else if (waveState === "confirming") {
      stateTimer += dt;
      const progress = Math.min(1, stateTimer / 0.55);
      confirmGlow = Math.sin(progress * Math.PI);
      waveX += Math.max(130, width * 0.12) * dt;
      if (stateTimer >= 0.55) {
        waveState = "pausing";
        stateTimer = 0;
      }
    } else if (waveState === "pausing") {
      stateTimer += dt;
      if (stateTimer >= 1.8) {
        launchPredictionWave();
      }
    }

    renderFrame(sigma, confirmGlow, false);
    rafId = requestAnimationFrame(animateWave);
  }

  function startLoop(): void {
    if (prefersReducedMotion || document.hidden || rafId !== null) return;
    lastTimestamp = 0;
    rafId = requestAnimationFrame(animateWave);
  }

  function resizeCanvas(force = false): void {
    const nextWidth = window.innerWidth;
    const nextHeight = window.innerHeight;

    if (!force && lastBuiltWidth > 0) {
      const widthChanged = Math.abs(nextWidth - lastBuiltWidth) >= 2;
      const heightChangedSignificantly =
        Math.abs(nextHeight - lastBuiltHeight) >= MOBILE_HEIGHT_JITTER_THRESHOLD;
      if (!widthChanged && !heightChangedSignificantly) {
        return;
      }
    }

    width = nextWidth;
    height = nextHeight;
    lastBuiltWidth = width;
    lastBuiltHeight = height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    buildNetwork();
    launchPredictionWave();

    if (prefersReducedMotion) {
      renderFrame(Math.max(100, width * 0.115), 0.85, true);
    }
  }

  function handleResize(): void {
    if (resizeTimer !== null) {
      window.clearTimeout(resizeTimer);
    }
    resizeTimer = window.setTimeout(() => {
      resizeTimer = null;
      resizeCanvas(false);
    }, RESIZE_DEBOUNCE_MS);
  }

  function handleVisibilityChange(): void {
    if (document.hidden) {
      stopLoop();
    } else if (!prefersReducedMotion) {
      startLoop();
    }
  }

  function handleReducedMotionChange(event: MediaQueryListEvent): void {
    prefersReducedMotion = event.matches;
    if (prefersReducedMotion) {
      stopLoop();
      renderFrame(Math.max(100, width * 0.115), 0.85, true);
    } else {
      launchPredictionWave();
      startLoop();
    }
  }

  resizeCanvas(true);
  if (!prefersReducedMotion) {
    startLoop();
  }

  window.addEventListener("resize", handleResize, { passive: true });
  document.addEventListener("visibilitychange", handleVisibilityChange);
  reducedMotionQuery.addEventListener("change", handleReducedMotionChange);

  return () => {
    stopLoop();
    if (resizeTimer !== null) {
      window.clearTimeout(resizeTimer);
    }
    window.removeEventListener("resize", handleResize);
    document.removeEventListener("visibilitychange", handleVisibilityChange);
    reducedMotionQuery.removeEventListener("change", handleReducedMotionChange);
  };
}

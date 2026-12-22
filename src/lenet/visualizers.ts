import {
  INFERNO_LUT,
  RDBU_R_LUT,
  normalizeSymmetric,
  sampleInferno,
  sampleRdBuR,
} from "./colormaps";
import type { Conv1FiltersSnapshot } from "./model";

/**
 * Renderizadores HiDPI para el laboratorio LeNet-5.
 * 100% libres de estilos inline en DOM para cumplimiento estricto de CSP (`style-src 'self'`).
 */

const KERNEL_GRID = 5;
const KERNEL_CELL_PX = 30;
const KERNEL_CANVAS_PX = KERNEL_GRID * KERNEL_CELL_PX; // 150x150

const MAP_GRID = 28;
const MAP_CELL_PX = 10;
const MAP_CANVAS_PX = MAP_GRID * MAP_CELL_PX; // 280x280

const MAP_ANIMATION_DURATION_MS = 540;
const BAR_ANIMATION_DURATION_MS = 480;
const NUM_CLASSES = 10;

const IDLE_SURFACE_BG = "#070c13";
const IDLE_GRID_LINE = "rgba(24, 188, 156, 0.055)";

function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function easeOutCubic(t: number): number {
  const inv = 1 - Math.max(0, Math.min(1, t));
  return 1 - inv * inv * inv;
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  const r = Math.max(0, Math.min(radius, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.arcTo(x + w, y, x + w, y + r, r);
  ctx.lineTo(x + w, y + h - r);
  ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
  ctx.lineTo(x + r, y + h);
  ctx.arcTo(x, y + h, x, y + h - r, r);
  ctx.lineTo(x, y + r);
  ctx.arcTo(x, y, x + r, y, r);
  ctx.closePath();
}

/**
 * Placeholder sobrio mientras se descargan los pesos reales de conv-1.
 */
export function renderEmptyConv1Filters(
  canvases: readonly HTMLCanvasElement[],
): void {
  for (const canvas of canvases) {
    canvas.width = KERNEL_CANVAS_PX;
    canvas.height = KERNEL_CANVAS_PX;
    const ctx = canvas.getContext("2d");
    if (ctx === null) continue;

    ctx.fillStyle = "#0b1520";
    ctx.fillRect(0, 0, KERNEL_CANVAS_PX, KERNEL_CANVAS_PX);

    ctx.strokeStyle = "rgba(24, 188, 156, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < KERNEL_GRID; i++) {
      const pos = i * KERNEL_CELL_PX + 0.5;
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, KERNEL_CANVAS_PX);
      ctx.moveTo(0, pos);
      ctx.lineTo(KERNEL_CANVAS_PX, pos);
    }
    ctx.stroke();
  }
}

/**
 * Dibuja los 6 filtros reales 5x5 de `conv-1` con paleta divergente `RdBu_r`
 * bajo normalizacion simetrica global (`CenteredNorm`).
 */
export function renderConv1Filters(
  canvases: readonly HTMLCanvasElement[],
  snapshot: Conv1FiltersSnapshot,
): void {
  const maxAbs = snapshot.globalMaxAbs;

  for (let f = 0; f < canvases.length; f++) {
    const canvas = canvases[f];
    const filter = snapshot.filters[f];
    if (canvas === undefined || filter === undefined) continue;

    canvas.width = KERNEL_CANVAS_PX;
    canvas.height = KERNEL_CANVAS_PX;
    const ctx = canvas.getContext("2d");
    if (ctx === null) continue;

    ctx.imageSmoothingEnabled = false;

    for (let row = 0; row < KERNEL_GRID; row++) {
      for (let col = 0; col < KERNEL_GRID; col++) {
        const weight = filter.weights5x5[row * KERNEL_GRID + col] ?? 0;
        const normalized = normalizeSymmetric(weight, maxAbs);
        const [r, g, b] = sampleRdBuR(normalized);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(
          col * KERNEL_CELL_PX,
          row * KERNEL_CELL_PX,
          KERNEL_CELL_PX,
          KERNEL_CELL_PX,
        );
      }
    }

    // Divisiones sutiles entre las 25 celdas del kernel
    ctx.strokeStyle = "rgba(10, 17, 24, 0.34)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let i = 1; i < KERNEL_GRID; i++) {
      const pos = i * KERNEL_CELL_PX;
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, KERNEL_CANVAS_PX);
      ctx.moveTo(0, pos);
      ctx.lineTo(KERNEL_CANVAS_PX, pos);
    }
    ctx.stroke();

    // Marco interior fino para contraste sobre fondo oscuro
    ctx.strokeStyle = "rgba(240, 246, 252, 0.14)";
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, KERNEL_CANVAS_PX - 2, KERNEL_CANVAS_PX - 2);
  }
}

function renderLutBar(
  canvas: HTMLCanvasElement,
  lut: Uint8Array,
  showZeroTick: boolean,
): void {
  const width = 256;
  const height = 16;
  canvas.width = width;
  canvas.height = height;

  const ctx = canvas.getContext("2d");
  if (ctx === null) return;

  const imgData = ctx.createImageData(width, height);
  const pixels = imgData.data;

  for (let x = 0; x < width; x++) {
    const base = x * 3;
    const r = lut[base] ?? 0;
    const g = lut[base + 1] ?? 0;
    const b = lut[base + 2] ?? 0;

    for (let y = 0; y < height; y++) {
      const offset = (y * width + x) * 4;
      pixels[offset] = r;
      pixels[offset + 1] = g;
      pixels[offset + 2] = b;
      pixels[offset + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);

  if (showZeroTick) {
    ctx.fillStyle = "rgba(10, 17, 24, 0.72)";
    ctx.fillRect(127, 0, 2, height);
  }
}

export function renderRdBuLegend(canvas: HTMLCanvasElement): void {
  renderLutBar(canvas, RDBU_R_LUT, true);
}

export function renderInfernoLegend(canvas: HTMLCanvasElement): void {
  renderLutBar(canvas, INFERNO_LUT, false);
}

/**
 * Muestra la matriz real 28x28 centrada por centro de masa que ingresa a LeNet-5.
 */
export function renderMnistPreview(
  canvas: HTMLCanvasElement,
  previewUint8: Uint8ClampedArray | null,
): void {
  canvas.width = MAP_GRID;
  canvas.height = MAP_GRID;
  const ctx = canvas.getContext("2d");
  if (ctx === null) return;

  ctx.imageSmoothingEnabled = false;

  if (previewUint8 === null) {
    ctx.fillStyle = "#060b11";
    ctx.fillRect(0, 0, MAP_GRID, MAP_GRID);

    ctx.fillStyle = "rgba(24, 188, 156, 0.16)";
    ctx.fillRect(13, 6, 2, 16);
    ctx.fillRect(6, 13, 16, 2);
    return;
  }

  const copied = new Uint8ClampedArray(previewUint8);
  const imgData = new ImageData(copied, MAP_GRID, MAP_GRID);
  ctx.putImageData(imgData, 0, 0);
}

export interface FeatureMapsAnimationCallbacks {
  readonly onMidpoint?: () => void;
  readonly onComplete?: () => void;
}

/**
 * Anima simultaneamente los 6 mapas de caracteristicas 28x28 de `conv-1` fila por fila
 * usando la escala global compartida [0, globalMaxActivation] en paleta `inferno`.
 */
export class FeatureMapsAnimator {
  private readonly canvases: readonly HTMLCanvasElement[];
  private readonly contexts: readonly (CanvasRenderingContext2D | null)[];
  private readonly offscreenCanvases: readonly HTMLCanvasElement[];
  private rafId: number | null = null;

  public constructor(canvases: readonly HTMLCanvasElement[]) {
    this.canvases = canvases;
    this.contexts = canvases.map((canvas) => {
      canvas.width = MAP_CANVAS_PX;
      canvas.height = MAP_CANVAS_PX;
      return canvas.getContext("2d");
    });

    this.offscreenCanvases = canvases.map(() => {
      const off = document.createElement("canvas");
      off.width = MAP_GRID;
      off.height = MAP_GRID;
      return off;
    });

    this.reset();
  }

  public cancel(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  public reset(): void {
    this.cancel();
    for (let i = 0; i < this.canvases.length; i++) {
      const ctx = this.contexts[i];
      if (ctx === null || ctx === undefined) continue;
      this.drawIdleBackdrop(ctx, 0, MAP_CANVAS_PX);
    }
  }

  public animateRowByRow(
    featureMaps: readonly Float32Array[],
    globalMaxActivation: number,
    callbacks: FeatureMapsAnimationCallbacks = {},
  ): void {
    this.cancel();
    this.prepareInfernoBuffers(featureMaps, globalMaxActivation);

    if (prefersReducedMotion()) {
      this.renderFrame(MAP_GRID, false);
      callbacks.onMidpoint?.();
      callbacks.onComplete?.();
      return;
    }

    const startTime = performance.now();
    let midpointFired = false;

    const step = (now: number): void => {
      const elapsed = now - startTime;
      const rawProgress = Math.min(1, elapsed / MAP_ANIMATION_DURATION_MS);

      if (!midpointFired && rawProgress >= 0.62) {
        midpointFired = true;
        callbacks.onMidpoint?.();
      }

      if (rawProgress >= 1) {
        this.rafId = null;
        this.renderFrame(MAP_GRID, false);
        if (!midpointFired) {
          midpointFired = true;
          callbacks.onMidpoint?.();
        }
        callbacks.onComplete?.();
        return;
      }

      // Barrido uniforme de fila 0 a fila 27 simultaneamente en las 6 matrices
      const exactRow = rawProgress * MAP_GRID;
      this.renderFrame(exactRow, true);
      this.rafId = requestAnimationFrame(step);
    };

    this.rafId = requestAnimationFrame(step);
  }

  private prepareInfernoBuffers(
    featureMaps: readonly Float32Array[],
    globalMaxActivation: number,
  ): void {
    const safeMax =
      Number.isFinite(globalMaxActivation) && globalMaxActivation > 1e-8
        ? globalMaxActivation
        : 1;

    for (let i = 0; i < this.offscreenCanvases.length; i++) {
      const offCanvas = this.offscreenCanvases[i];
      const map = featureMaps[i];
      if (offCanvas === undefined || map === undefined) continue;

      const offCtx = offCanvas.getContext("2d");
      if (offCtx === null) continue;

      const imgData = offCtx.createImageData(MAP_GRID, MAP_GRID);
      const pixels = imgData.data;

      for (let pos = 0; pos < MAP_GRID * MAP_GRID; pos++) {
        const activation = map[pos] ?? 0;
        const normalized =
          globalMaxActivation > 1e-8 ? activation / safeMax : 0;
        const [r, g, b] = sampleInferno(normalized);
        const offset = pos * 4;
        pixels[offset] = r;
        pixels[offset + 1] = g;
        pixels[offset + 2] = b;
        pixels[offset + 3] = 255;
      }

      offCtx.putImageData(imgData, 0, 0);
    }
  }

  private drawIdleBackdrop(
    ctx: CanvasRenderingContext2D,
    startY: number,
    endY: number,
  ): void {
    if (endY <= startY) return;

    ctx.fillStyle = IDLE_SURFACE_BG;
    ctx.fillRect(0, startY, MAP_CANVAS_PX, endY - startY);

    ctx.strokeStyle = IDLE_GRID_LINE;
    ctx.lineWidth = 1;
    ctx.beginPath();

    // Cuadricula sutil cada 4 celdas (7 divisiones) para estetica tecnica limpia
    for (let cell = 4; cell < MAP_GRID; cell += 4) {
      const pos = cell * MAP_CELL_PX + 0.5;
      ctx.moveTo(pos, startY);
      ctx.lineTo(pos, endY);
      if (pos >= startY && pos <= endY) {
        ctx.moveTo(0, pos);
        ctx.lineTo(MAP_CANVAS_PX, pos);
      }
    }
    ctx.stroke();
  }

  private renderFrame(exactRow: number, showScanline: boolean): void {
    const completedRows = Math.min(MAP_GRID, Math.floor(exactRow));
    const revealedY = completedRows * MAP_CELL_PX;

    for (let i = 0; i < this.canvases.length; i++) {
      const ctx = this.contexts[i];
      const offCanvas = this.offscreenCanvases[i];
      if (
        ctx === null ||
        ctx === undefined ||
        offCanvas === undefined
      ) {
        continue;
      }

      ctx.imageSmoothingEnabled = false;

      // 1. Filas reveladas con colores exactos inferno
      if (completedRows > 0) {
        ctx.drawImage(
          offCanvas,
          0,
          0,
          MAP_GRID,
          completedRows,
          0,
          0,
          MAP_CANVAS_PX,
          revealedY,
        );
      }

      // 2. Filas pendientes con fondo oscuro tecnico
      if (completedRows < MAP_GRID) {
        this.drawIdleBackdrop(ctx, revealedY, MAP_CANVAS_PX);
      }

      // 3. Frente luminoso del barrido convolucional fila por fila
      if (showScanline && completedRows < MAP_GRID) {
        // Pre-iluminacion suave de la fila activa
        ctx.drawImage(
          offCanvas,
          0,
          completedRows,
          MAP_GRID,
          1,
          0,
          revealedY,
          MAP_CANVAS_PX,
          MAP_CELL_PX,
        );

        const glowGrad = ctx.createLinearGradient(
          0,
          Math.max(0, revealedY - 10),
          0,
          Math.min(MAP_CANVAS_PX, revealedY + MAP_CELL_PX + 8),
        );
        glowGrad.addColorStop(0, "rgba(46, 230, 197, 0)");
        glowGrad.addColorStop(0.45, "rgba(46, 230, 197, 0.38)");
        glowGrad.addColorStop(0.75, "rgba(252, 255, 164, 0.68)");
        glowGrad.addColorStop(1, "rgba(46, 230, 197, 0)");

        ctx.fillStyle = glowGrad;
        ctx.fillRect(
          0,
          Math.max(0, revealedY - 10),
          MAP_CANVAS_PX,
          MAP_CELL_PX + 18,
        );

        ctx.fillStyle = "rgba(252, 255, 164, 0.92)";
        ctx.fillRect(0, revealedY + MAP_CELL_PX - 2, MAP_CANVAS_PX, 2);
      }
    }
  }
}

/**
 * Grafico horizontal HiDPI de probabilidades 0..9 para "Prediccion LeNet".
 * Usa #18bc9c (color primario todoendatos.com) y animacion suave `easeOutCubic`.
 */
export class ProbabilityBarChart {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly resizeObserver: ResizeObserver | null;

  private cssWidth = 300;
  private cssHeight = 250;
  private dpr = 1;

  private displayedProbs: number[] = Array.from({ length: NUM_CLASSES }, () => 0);
  private predictedDigit = -1;
  private hasPrediction = false;
  private rafId: number | null = null;

  public constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const context = canvas.getContext("2d");
    if (context === null) {
      throw new Error("No se pudo inicializar el contexto 2D del grafico de barras.");
    }
    this.ctx = context;

    this.syncDimensions();
    this.render();

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => {
        if (this.syncDimensions()) {
          this.render();
        }
      });
      this.resizeObserver.observe(this.canvas);
    } else {
      this.resizeObserver = null;
    }
  }

  public cancel(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  public reset(): void {
    this.cancel();
    this.displayedProbs = Array.from({ length: NUM_CLASSES }, () => 0);
    this.predictedDigit = -1;
    this.hasPrediction = false;
    this.syncDimensions();
    this.render();
  }

  public animateTo(
    probabilities: readonly number[],
    predictedDigit: number,
  ): void {
    this.cancel();
    this.syncDimensions();

    const target = Array.from({ length: NUM_CLASSES }, (_, idx) => {
      const val = probabilities[idx] ?? 0;
      return Number.isFinite(val) ? Math.max(0, Math.min(1, val)) : 0;
    });

    this.predictedDigit = predictedDigit;
    this.hasPrediction = true;

    if (prefersReducedMotion()) {
      this.displayedProbs = target;
      this.render();
      return;
    }

    // Siempre crece limpiamente desde 0 para que la animacion de cada prediccion luzca nitida
    const startValues = Array.from({ length: NUM_CLASSES }, () => 0);
    const startTime = performance.now();

    const step = (now: number): void => {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / BAR_ANIMATION_DURATION_MS);
      const eased = easeOutCubic(t);

      for (let i = 0; i < NUM_CLASSES; i++) {
        const from = startValues[i] ?? 0;
        const to = target[i] ?? 0;
        this.displayedProbs[i] = from + (to - from) * eased;
      }

      this.render();

      if (t < 1) {
        this.rafId = requestAnimationFrame(step);
      } else {
        this.rafId = null;
        this.displayedProbs = target;
        this.render();
      }
    };

    this.rafId = requestAnimationFrame(step);
  }

  public dispose(): void {
    this.cancel();
    this.resizeObserver?.disconnect();
  }

  private syncDimensions(): boolean {
    const rect = this.canvas.getBoundingClientRect();
    const nextW = rect.width > 0 ? rect.width : this.cssWidth;
    const nextH = rect.height > 0 ? rect.height : this.cssHeight;
    const nextDpr = Math.min(window.devicePixelRatio || 1, 2);

    const pixelW = Math.max(1, Math.round(nextW * nextDpr));
    const pixelH = Math.max(1, Math.round(nextH * nextDpr));

    if (
      this.canvas.width === pixelW &&
      this.canvas.height === pixelH &&
      Math.abs(this.cssWidth - nextW) < 0.5 &&
      Math.abs(this.cssHeight - nextH) < 0.5
    ) {
      return false;
    }

    this.cssWidth = nextW;
    this.cssHeight = nextH;
    this.dpr = nextDpr;
    this.canvas.width = pixelW;
    this.canvas.height = pixelH;
    return true;
  }

  private render(): void {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padTop = 4;
    const padBottom = 4;
    const digitX = 11;
    const axisX = 24;
    const barStartX = 31;
    const pctColWidth = 52;
    const barTrackWidth = Math.max(36, w - barStartX - pctColWidth);
    const usableH = Math.max(100, h - padTop - padBottom);
    const rowH = usableH / NUM_CLASSES;
    const barH = Math.min(12, Math.max(8, rowH * 0.52));

    // Eje vertical sutil a la izquierda de las barras
    ctx.strokeStyle = "rgba(159, 179, 200, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(axisX + 0.5, padTop + 2);
    ctx.lineTo(axisX + 0.5, h - padBottom - 2);
    ctx.stroke();

    ctx.textBaseline = "middle";

    for (let digit = 0; digit < NUM_CLASSES; digit++) {
      const value = this.displayedProbs[digit] ?? 0;
      const isWinner = this.hasPrediction && digit === this.predictedDigit;
      const rowTop = padTop + digit * rowH;
      const centerY = rowTop + rowH * 0.5;
      const barY = centerY - barH * 0.5;

      // Resalte sutil de la fila ganadora
      if (isWinner) {
        drawRoundedRectPath(ctx, 1, rowTop + 1, w - 2, rowH - 2, 6);
        ctx.fillStyle = "rgba(24, 188, 156, 0.11)";
        ctx.fill();
        ctx.strokeStyle = "rgba(46, 230, 197, 0.3)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Etiqueta del digito (0..9)
      ctx.font = `${isWinner ? "700" : "500"} 12px "JetBrains Mono Variable", "JetBrains Mono", ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.fillStyle = isWinner
        ? "#2ee6c5"
        : this.hasPrediction
          ? "#9fb3c8"
          : "#6c8299";
      ctx.fillText(String(digit), digitX, centerY + 0.5);

      // Pista oscura redondeada
      drawRoundedRectPath(
        ctx,
        barStartX,
        barY,
        barTrackWidth,
        barH,
        barH * 0.5,
      );
      ctx.fillStyle = "#0a1520";
      ctx.fill();
      ctx.strokeStyle = isWinner
        ? "rgba(46, 230, 197, 0.26)"
        : "rgba(24, 188, 156, 0.13)";
      ctx.lineWidth = 0.85;
      ctx.stroke();

      // Barra de probabilidad en #18bc9c
      if (value > 0.0004) {
        const fillW = Math.max(barH * 0.65, value * barTrackWidth);
        ctx.save();
        drawRoundedRectPath(
          ctx,
          barStartX,
          barY,
          Math.min(barTrackWidth, fillW),
          barH,
          barH * 0.5,
        );

        if (isWinner) {
          const grad = ctx.createLinearGradient(
            barStartX,
            0,
            barStartX + barTrackWidth,
            0,
          );
          grad.addColorStop(0, "#18bc9c");
          grad.addColorStop(1, "#2ee6c5");
          ctx.fillStyle = grad;
          ctx.shadowColor = "rgba(46, 230, 197, 0.45)";
          ctx.shadowBlur = 10;
        } else {
          ctx.fillStyle = "rgba(24, 188, 156, 0.62)";
        }
        ctx.fill();
        ctx.restore();
      }

      // Porcentaje numerico a la derecha
      const pctText = `${(value * 100).toFixed(1)}%`;
      ctx.font = `${isWinner ? "700" : "400"} 11px "JetBrains Mono Variable", "JetBrains Mono", ui-monospace, monospace`;
      ctx.textAlign = "right";
      ctx.fillStyle = isWinner
        ? "#f0f6fc"
        : this.hasPrediction
          ? "#9fb3c8"
          : "#53687e";
      ctx.fillText(pctText, w - 6, centerY + 0.5);
    }
  }
}

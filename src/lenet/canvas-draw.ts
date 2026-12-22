/**
 * Controlador del lienzo de dibujo interactivo para LeNet-5.
 * Mantiene un buffer interno de alta resolucion (280x280) sobre fondo negro puro (#000000)
 * para entregar tinta limpia a `preprocessCanvasToMnist`, con suavizado cuadratico por
 * punto medio y auto-inferencia mediante debounce (460 ms) al concluir los trazos.
 */

export interface DrawingCanvasOptions {
  readonly canvas: HTMLCanvasElement;
  readonly debounceMs?: number;
  readonly strokeWidth?: number;
  readonly onStrokeStart?: () => void;
  readonly onStrokeEnd?: () => void;
  readonly onDrawingComplete?: (canvas: HTMLCanvasElement) => void;
}

interface Point2D {
  readonly x: number;
  readonly y: number;
}

const INTERNAL_CANVAS_SIZE = 280;
const DEFAULT_DEBOUNCE_MS = 460;
const DEFAULT_STROKE_WIDTH = 22;
const CANVAS_BG_COLOR = "#000000";
const CANVAS_STROKE_COLOR = "#ffffff";

export class DrawingCanvasController {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly debounceMs: number;
  private readonly strokeWidth: number;
  private readonly onStrokeStart?: () => void;
  private readonly onStrokeEnd?: () => void;
  private readonly onDrawingComplete?: (canvas: HTMLCanvasElement) => void;

  private activePointerId: number | null = null;
  private lastPoint: Point2D | null = null;
  private lastMidPoint: Point2D | null = null;
  private inkPresent = false;
  private inferenceTimer: number | null = null;

  public constructor(options: DrawingCanvasOptions) {
    this.canvas = options.canvas;
    this.debounceMs = options.debounceMs ?? DEFAULT_DEBOUNCE_MS;
    this.strokeWidth = options.strokeWidth ?? DEFAULT_STROKE_WIDTH;
    this.onStrokeStart = options.onStrokeStart;
    this.onStrokeEnd = options.onStrokeEnd;
    this.onDrawingComplete = options.onDrawingComplete;

    // Resolucion interna fija 280x280 (exactamente 10x MNIST) sin tocar estilos inline
    this.canvas.width = INTERNAL_CANVAS_SIZE;
    this.canvas.height = INTERNAL_CANVAS_SIZE;

    const context = this.canvas.getContext("2d", { willReadFrequently: true });
    if (context === null) {
      throw new Error("No se pudo inicializar el contexto 2D del lienzo de dibujo.");
    }
    this.ctx = context;

    this.paintCleanBackground();
    this.bindEvents();
  }

  public hasStrokes(): boolean {
    return this.inkPresent;
  }

  public cancelPendingInference(): void {
    if (this.inferenceTimer !== null) {
      window.clearTimeout(this.inferenceTimer);
      this.inferenceTimer = null;
    }
  }

  public clear(): void {
    this.cancelPendingInference();
    this.activePointerId = null;
    this.lastPoint = null;
    this.lastMidPoint = null;
    this.inkPresent = false;
    this.paintCleanBackground();
  }

  public dispose(): void {
    this.cancelPendingInference();
    this.canvas.removeEventListener("pointerdown", this.handlePointerDown);
    this.canvas.removeEventListener("pointermove", this.handlePointerMove);
    this.canvas.removeEventListener("pointerup", this.handlePointerUp);
    this.canvas.removeEventListener("pointercancel", this.handlePointerCancel);
    this.canvas.removeEventListener("contextmenu", this.handleContextMenu);
  }

  private paintCleanBackground(): void {
    this.ctx.save();
    this.ctx.globalCompositeOperation = "source-over";
    this.ctx.fillStyle = CANVAS_BG_COLOR;
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.ctx.restore();
  }

  private configureBrush(): void {
    this.ctx.strokeStyle = CANVAS_STROKE_COLOR;
    this.ctx.fillStyle = CANVAS_STROKE_COLOR;
    this.ctx.lineWidth = this.strokeWidth;
    this.ctx.lineCap = "round";
    this.ctx.lineJoin = "round";
  }

  private toCanvasPoint(event: PointerEvent): Point2D {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = rect.width > 0 ? this.canvas.width / rect.width : 1;
    const scaleY = rect.height > 0 ? this.canvas.height / rect.height : 1;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  private drawDot(point: Point2D): void {
    this.configureBrush();
    this.ctx.beginPath();
    this.ctx.arc(point.x, point.y, this.strokeWidth * 0.5, 0, Math.PI * 2);
    this.ctx.fill();
  }

  private extendStroke(nextPoint: Point2D): void {
    if (this.lastPoint === null || this.lastMidPoint === null) {
      this.lastPoint = nextPoint;
      this.lastMidPoint = nextPoint;
      this.drawDot(nextPoint);
      return;
    }

    const dx = nextPoint.x - this.lastPoint.x;
    const dy = nextPoint.y - this.lastPoint.y;
    if (dx * dx + dy * dy < 0.35) {
      return;
    }

    const midPoint: Point2D = {
      x: (this.lastPoint.x + nextPoint.x) * 0.5,
      y: (this.lastPoint.y + nextPoint.y) * 0.5,
    };

    this.configureBrush();
    this.ctx.beginPath();
    this.ctx.moveTo(this.lastMidPoint.x, this.lastMidPoint.y);
    this.ctx.quadraticCurveTo(
      this.lastPoint.x,
      this.lastPoint.y,
      midPoint.x,
      midPoint.y,
    );
    this.ctx.stroke();

    this.lastMidPoint = midPoint;
    this.lastPoint = nextPoint;
  }

  private finishStroke(finalPoint: Point2D | null): void {
    if (
      finalPoint !== null &&
      this.lastPoint !== null &&
      this.lastMidPoint !== null
    ) {
      this.configureBrush();
      this.ctx.beginPath();
      this.ctx.moveTo(this.lastMidPoint.x, this.lastMidPoint.y);
      this.ctx.quadraticCurveTo(
        this.lastPoint.x,
        this.lastPoint.y,
        finalPoint.x,
        finalPoint.y,
      );
      this.ctx.stroke();
    }

    this.activePointerId = null;
    this.lastPoint = null;
    this.lastMidPoint = null;
    this.onStrokeEnd?.();
    this.scheduleInference();
  }

  private scheduleInference(): void {
    this.cancelPendingInference();
    if (!this.inkPresent) {
      return;
    }

    this.inferenceTimer = window.setTimeout(() => {
      this.inferenceTimer = null;
      if (this.inkPresent && this.activePointerId === null) {
        this.onDrawingComplete?.(this.canvas);
      }
    }, this.debounceMs);
  }

  private bindEvents(): void {
    this.canvas.addEventListener("pointerdown", this.handlePointerDown);
    this.canvas.addEventListener("pointermove", this.handlePointerMove);
    this.canvas.addEventListener("pointerup", this.handlePointerUp);
    this.canvas.addEventListener("pointercancel", this.handlePointerCancel);
    this.canvas.addEventListener("contextmenu", this.handleContextMenu);
  }

  private readonly handleContextMenu = (event: MouseEvent): void => {
    event.preventDefault();
  };

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (event.pointerType === "mouse" && event.button !== 0) {
      return;
    }
    if (this.activePointerId !== null) {
      return;
    }

    event.preventDefault();
    this.cancelPendingInference();
    this.activePointerId = event.pointerId;

    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch {
      // Eventos sinteticos o navegadores sin captura activa
    }

    const startPoint = this.toCanvasPoint(event);
    this.lastPoint = startPoint;
    this.lastMidPoint = startPoint;
    this.inkPresent = true;
    this.drawDot(startPoint);
    this.onStrokeStart?.();
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }

    event.preventDefault();
    const coalesced =
      typeof event.getCoalescedEvents === "function"
        ? event.getCoalescedEvents()
        : [];
    const samples = coalesced.length > 0 ? coalesced : [event];

    for (const sample of samples) {
      this.extendStroke(this.toCanvasPoint(sample));
    }
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }

    event.preventDefault();
    try {
      if (this.canvas.hasPointerCapture(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignorar si ya fue liberada
    }

    this.finishStroke(this.toCanvasPoint(event));
  };

  private readonly handlePointerCancel = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }

    try {
      if (this.canvas.hasPointerCapture(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignorar si ya fue liberada
    }

    this.finishStroke(null);
  };
}

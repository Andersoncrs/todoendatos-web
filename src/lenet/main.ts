import "../styles/main.css";
import { initNeuralCanvas } from "../scripts/neural-canvas";
import { DrawingCanvasController } from "./canvas-draw";
import { LeNetBrowserEngine, loadLeNetMetadata } from "./model";
import { preprocessCanvasToMnist } from "./preprocessing";
import {
  FeatureMapsAnimator,
  ProbabilityBarChart,
  renderConv1Filters,
  renderEmptyConv1Filters,
  renderInfernoLegend,
  renderMnistPreview,
  renderRdBuLegend,
} from "./visualizers";

const FILTER_COUNT = 6;
const MODEL_URL = "/models/lenet-5/model.json";
const METADATA_URL = "/models/lenet-5/metadata.json";

function requireElement<T extends HTMLElement>(
  id: string,
  ctor: new () => T,
): T | null {
  const el = document.getElementById(id);
  return el instanceof ctor ? el : null;
}

function formatSigned(value: number, decimals: number): string {
  const fixed = Math.abs(value).toFixed(decimals);
  return value >= 0 ? `+${fixed}` : `−${fixed}`;
}

function initLeNetLab(): void {
  // 1. Fondo interactivo neuronal consistente con todoendatos.com
  initNeuralCanvas("neural-canvas");

  // 2. Referencias DOM principales
  const statusPill = document.getElementById("model-status-pill");
  const statusText = document.getElementById("model-status-text");

  const drawStage = document.getElementById("draw-stage");
  const drawCanvas = requireElement("draw-canvas", HTMLCanvasElement);
  const drawStatusText = document.getElementById("draw-status-text");
  const clearBoardBtn = requireElement("clear-board-btn", HTMLButtonElement);
  const mnistPreviewCanvas = requireElement(
    "mnist-preview-canvas",
    HTMLCanvasElement,
  );

  const rdbuLegendCanvas = requireElement(
    "rdbu-legend-canvas",
    HTMLCanvasElement,
  );
  const rdbuMinLabel = document.getElementById("rdbu-min-label");
  const rdbuMaxLabel = document.getElementById("rdbu-max-label");

  const infernoLegendCanvas = requireElement(
    "inferno-legend-canvas",
    HTMLCanvasElement,
  );
  const infernoMaxLabel = document.getElementById("inferno-max-label");
  const featureMaxBadge = document.getElementById("feature-max-badge");

  const probChartCanvas = requireElement(
    "probability-chart-canvas",
    HTMLCanvasElement,
  );
  const predictedCard = document.getElementById("predicted-digit-card");
  const predictedDigitValue = document.getElementById("predicted-digit-value");
  const predictedConfidence = document.getElementById("predicted-confidence");
  const predictedLatency = document.getElementById("predicted-latency");
  const predictionLiveRegion = document.getElementById("prediction-live-region");

  if (
    drawCanvas === null ||
    mnistPreviewCanvas === null ||
    probChartCanvas === null
  ) {
    return;
  }

  const activeDrawCanvas: HTMLCanvasElement = drawCanvas;
  const activePreviewCanvas: HTMLCanvasElement = mnistPreviewCanvas;
  const activeProbChartCanvas: HTMLCanvasElement = probChartCanvas;

  const filterCanvases: HTMLCanvasElement[] = [];
  const featureMapCanvases: HTMLCanvasElement[] = [];

  for (let i = 0; i < FILTER_COUNT; i++) {
    const fCanvas = requireElement(`conv1-filter-${i}`, HTMLCanvasElement);
    const mCanvas = requireElement(`feature-map-${i}`, HTMLCanvasElement);
    if (fCanvas !== null) filterCanvases.push(fCanvas);
    if (mCanvas !== null) featureMapCanvases.push(mCanvas);
  }

  // 3. Inicializar visualizadores y leyendas cromaticas
  if (rdbuLegendCanvas !== null) {
    renderRdBuLegend(rdbuLegendCanvas);
  }
  if (infernoLegendCanvas !== null) {
    renderInfernoLegend(infernoLegendCanvas);
  }
  renderEmptyConv1Filters(filterCanvases);
  renderMnistPreview(activePreviewCanvas, null);

  const featureMapsAnimator = new FeatureMapsAnimator(featureMapCanvases);
  const probabilityChart = new ProbabilityBarChart(activeProbChartCanvas);
  const engine = new LeNetBrowserEngine();

  let inferenceGeneration = 0;
  let pendingInference = false;
  let loadFailed = false;

  function setModelStatus(
    state: "loading" | "ready" | "error",
    message: string,
  ): void {
    if (statusPill !== null) {
      statusPill.dataset["state"] = state;
    }
    if (statusText !== null) {
      statusText.textContent = message;
    }
  }

  function setDrawStatus(message: string): void {
    if (drawStatusText !== null) {
      drawStatusText.textContent = message;
    }
  }

  function resetPredictionPanels(): void {
    featureMapsAnimator.reset();
    probabilityChart.reset();
    renderMnistPreview(activePreviewCanvas, null);

    if (predictedCard !== null) {
      predictedCard.classList.remove("is-predicted", "prediction-pop");
    }
    if (predictedDigitValue !== null) {
      predictedDigitValue.textContent = "—";
    }
    if (predictedConfidence !== null) {
      predictedConfidence.textContent = "Esperando trazo";
    }
    if (predictedLatency !== null) {
      predictedLatency.textContent = "Inferencia local";
    }
    if (infernoMaxLabel !== null) {
      infernoMaxLabel.textContent = "máx";
    }
    if (featureMaxBadge !== null) {
      featureMaxBadge.textContent = "Escala global";
    }
    if (predictionLiveRegion !== null) {
      predictionLiveRegion.textContent = "";
    }
  }

  function runInferencePipeline(sourceCanvas: HTMLCanvasElement): void {
    inferenceGeneration += 1;
    const currentGen = inferenceGeneration;

    if (loadFailed) {
      setDrawStatus("Modelo no disponible");
      return;
    }

    if (!engine.isLoaded) {
      pendingInference = true;
      setDrawStatus("Cargando pesos...");
      return;
    }

    pendingInference = false;

    const preprocessed = preprocessCanvasToMnist(sourceCanvas);
    if (!preprocessed.hasInk) {
      resetPredictionPanels();
      setDrawStatus("Listo (0–9)");
      return;
    }

    renderMnistPreview(activePreviewCanvas, preprocessed.previewUint8);

    const prediction = engine.predict(preprocessed.tensor28x28);
    const maxActText = prediction.globalMaxActivation.toFixed(2);

    if (infernoMaxLabel !== null) {
      infernoMaxLabel.textContent = maxActText;
    }
    if (featureMaxBadge !== null) {
      featureMaxBadge.textContent = `máx: ${maxActText}`;
    }

    setDrawStatus("Activando...");

    let predictionRevealed = false;
    const revealPrediction = (): void => {
      if (predictionRevealed || currentGen !== inferenceGeneration) {
        return;
      }
      predictionRevealed = true;

      probabilityChart.animateTo(
        prediction.probabilities,
        prediction.predictedDigit,
      );

      const confidencePct = (prediction.confidence * 100).toFixed(1);
      const latencyText =
        prediction.inferenceTimeMs < 1
          ? "< 1 ms · CPU local"
          : `${prediction.inferenceTimeMs.toFixed(1)} ms · CPU local`;

      if (predictedDigitValue !== null) {
        predictedDigitValue.textContent = String(prediction.predictedDigit);
      }
      if (predictedConfidence !== null) {
        predictedConfidence.textContent = `${confidencePct}% confianza`;
      }
      if (predictedLatency !== null) {
        predictedLatency.textContent = latencyText;
      }

      if (predictedCard !== null) {
        predictedCard.classList.remove("prediction-pop");
        // Reflow limpio para reactivar la animacion CSS sin estilos inline
        void predictedCard.offsetWidth;
        predictedCard.classList.add("is-predicted", "prediction-pop");
      }

      if (predictionLiveRegion !== null) {
        predictionLiveRegion.textContent = `Predicción LeNet-5: dígito ${prediction.predictedDigit} con ${confidencePct} por ciento de confianza.`;
      }
    };

    featureMapsAnimator.animateRowByRow(
      prediction.featureMaps,
      prediction.globalMaxActivation,
      {
        onMidpoint: revealPrediction,
        onComplete: () => {
          if (currentGen !== inferenceGeneration) return;
          revealPrediction();
          setDrawStatus("Centrado ✓");
        },
      },
    );
  }

  // 4. Controlador de dibujo interactivo (sin boton "Predecir")
  const drawController = new DrawingCanvasController({
    canvas: activeDrawCanvas,
    debounceMs: 460,
    onStrokeStart: () => {
      inferenceGeneration += 1;
      featureMapsAnimator.cancel();
      probabilityChart.cancel();
      drawStage?.classList.add("has-ink");
      setDrawStatus("Dibujando...");
    },
    onStrokeEnd: () => {
      if (!loadFailed) {
        setDrawStatus("Detectando...");
      }
    },
    onDrawingComplete: (canvas) => {
      runInferencePipeline(canvas);
    },
  });

  // 5. Boton "Borrar tablero": limpia lienzo, vista 28x28, mapas y prediccion
  function resetWorkspace(): void {
    inferenceGeneration += 1;
    pendingInference = false;
    drawController.clear();
    drawStage?.classList.remove("has-ink");
    resetPredictionPanels();
    setDrawStatus(
      loadFailed ? "Error al cargar" : "Listo (0–9)",
    );
  }

  clearBoardBtn?.addEventListener("click", resetWorkspace);

  // 6. Carga asincrona del modelo real de Keras 3 exportado a TensorFlow.js
  setModelStatus("loading", "Cargando pesos LeNet-5 (241 KB)...");

  void Promise.all([
    engine.load(MODEL_URL),
    loadLeNetMetadata(METADATA_URL).catch(() => null),
  ])
    .then(([, metadata]) => {
      const snapshot = engine.getConv1Filters();
      renderConv1Filters(filterCanvases, snapshot);

      const maxAbsStr = snapshot.globalMaxAbs.toFixed(2);
      if (rdbuMinLabel !== null) {
        rdbuMinLabel.textContent = `−${maxAbsStr}`;
      }
      if (rdbuMaxLabel !== null) {
        rdbuMaxLabel.textContent = `+${maxAbsStr}`;
      }

      // Enriquecer etiquetas y tooltips tecnicos de cada filtro F1..F6
      for (const filter of snapshot.filters) {
        const idx = filter.index;
        const roleEl = document.getElementById(`conv1-role-${idx}`);
        const mapRoleEl = document.getElementById(`feature-role-${idx}`);
        const tileEl = document.getElementById(`conv1-tile-${idx}`);
        const mapTileEl = document.getElementById(`feature-tile-${idx}`);

        if (roleEl !== null) {
          roleEl.textContent = `b ${formatSigned(filter.bias, 2)}`;
        }
        if (mapRoleEl !== null) {
          mapRoleEl.textContent = filter.roleLabel;
        }

        const tooltip = `F${idx + 1} · ${filter.roleLabel} | b = ${formatSigned(filter.bias, 4)} | ‖W‖₂ = ${filter.l2Norm.toFixed(3)} | máx |w| = ${filter.maxAbsWeight.toFixed(3)}`;
        if (tileEl !== null) {
          tileEl.title = tooltip;
        }
        if (mapTileEl !== null) {
          mapTileEl.title = `Mapa de activación post-ReLU del filtro ${tooltip}`;
        }
      }

      const paramsCount = metadata?.architecture.trainable_params ?? 61706;
      const formattedParams = paramsCount.toLocaleString("en-US");
      setModelStatus("ready", `Modelo listo · ${formattedParams} parámetros`);

      if (pendingInference && drawController.hasStrokes()) {
        runInferencePipeline(activeDrawCanvas);
      }
    })
    .catch((error: unknown) => {
      loadFailed = true;
      pendingInference = false;
      console.error("Error cargando el modelo LeNet-5 en TensorFlow.js:", error);
      setModelStatus(
        "error",
        "No se pudo cargar el modelo LeNet-5. Recarga la página.",
      );
      setDrawStatus("Error al cargar pesos");
    });

  // Limpieza segura al abandonar la pagina
  window.addEventListener("pagehide", () => {
    drawController.dispose();
    featureMapsAnimator.cancel();
    probabilityChart.dispose();
    engine.dispose();
  });
}

initLeNetLab();

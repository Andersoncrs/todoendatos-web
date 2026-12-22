import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-cpu";
import * as tfLayers from "@tensorflow/tfjs-layers";

export interface Conv1FilterInfo {
  readonly index: number;
  readonly weights5x5: Float32Array;
  readonly bias: number;
  readonly l2Norm: number;
  readonly maxAbsWeight: number;
  readonly roleLabel: string;
}

export interface Conv1FiltersSnapshot {
  readonly filters: readonly Conv1FilterInfo[];
  readonly globalMaxAbs: number;
}

export interface LeNetPrediction {
  readonly featureMaps: readonly Float32Array[];
  readonly globalMaxActivation: number;
  readonly probabilities: readonly number[];
  readonly predictedDigit: number;
  readonly confidence: number;
  readonly inferenceTimeMs: number;
}

export interface LeNetLayerMetadata {
  readonly name: string;
  readonly type: string;
  readonly output_shape: readonly number[];
  readonly params: number;
  readonly receptive_field: number;
}

export interface LeNetFilterMetadata {
  readonly index: number;
  readonly label: string;
  readonly bias: number;
  readonly l1_norm: number;
  readonly l2_norm: number;
  readonly sum_weights: number;
  readonly max_abs_weight: number;
  readonly geo_threshold: number;
  readonly max_abs_cosine: number;
  readonly dead_relu_pct_val: number;
}

export interface LeNetProductionMetrics {
  readonly epochs_run: number;
  readonly best_epoch: number;
  readonly train_loss: number;
  readonly train_accuracy: number;
  readonly val_loss: number;
  readonly val_accuracy: number;
  readonly test_loss: number;
  readonly test_accuracy: number;
  readonly test_errors: number;
  readonly sec_per_epoch_cpu: number;
}

export interface LeNetBaseMetrics {
  readonly epochs_run: number;
  readonly best_epoch: number;
  readonly train_loss: number;
  readonly train_accuracy: number;
  readonly val_loss: number;
  readonly val_accuracy: number;
  readonly test_loss: number;
  readonly test_accuracy: number;
  readonly sec_per_epoch_cpu: number;
}

export interface LeNetMiniCnnMetrics {
  readonly total_params: number;
  readonly trainable_params: number;
  readonly epochs_run: number;
  readonly best_epoch: number;
  readonly val_loss: number;
  readonly val_accuracy: number;
  readonly test_loss: number;
  readonly test_accuracy: number;
  readonly sec_per_epoch_cpu: number;
}

export interface LeNetMetadata {
  readonly model_name: string;
  readonly framework_training: string;
  readonly export_format: string;
  readonly exported_at_utc: string;
  readonly dataset: {
    readonly name: string;
    readonly input_shape: readonly number[];
    readonly preprocessing_web: string;
    readonly splits: {
      readonly train: number;
      readonly validation: number;
      readonly test: number;
    };
  };
  readonly architecture: {
    readonly total_params: number;
    readonly trainable_params: number;
    readonly conv_params: number;
    readonly dense_params: number;
    readonly shard_bytes: number;
    readonly layers: readonly LeNetLayerMetadata[];
  };
  readonly metrics: {
    readonly production: LeNetProductionMetrics;
    readonly base: LeNetBaseMetrics;
    readonly mini_cnn_3x3_gap: LeNetMiniCnnMetrics;
  };
  readonly conv1_filters: readonly LeNetFilterMetadata[];
  readonly conv1_global_max_abs_weight: number;
}

const INPUT_SIZE = 28;
const INPUT_PIXELS = INPUT_SIZE * INPUT_SIZE;
const CONV1_FILTERS_COUNT = 6;
const CONV1_KERNEL_SIZE = 5;
const CONV1_KERNEL_PIXELS = CONV1_KERNEL_SIZE * CONV1_KERNEL_SIZE;
const NUM_CLASSES = 10;

const CONV1_ROLE_LABELS: readonly string[] = [
  "Masa/Trazo",
  "Vertical Der.",
  "Diagonal SO",
  "Horizontal Inf.",
  "Horizontal Sup.",
  "Diagonal NE",
];

function asSingleSymbolicTensor(
  output: tfLayers.SymbolicTensor | tfLayers.SymbolicTensor[],
  layerName: string,
): tfLayers.SymbolicTensor {
  if (Array.isArray(output)) {
    const first = output[0];
    if (first === undefined) {
      throw new Error(`La capa "${layerName}" no produjo tensores simbolicos.`);
    }
    return first;
  }
  return output;
}

/**
 * Carga opcionalmente los metadatos exportados junto al modelo LeNet-5.
 */
export async function loadLeNetMetadata(
  metadataUrl = "/models/lenet-5/metadata.json",
): Promise<LeNetMetadata> {
  const response = await fetch(metadataUrl);
  if (!response.ok) {
    throw new Error(
      `No se pudo cargar metadata.json (${response.status} ${response.statusText}) desde ${metadataUrl}`,
    );
  }
  return (await response.json()) as LeNetMetadata;
}

/**
 * Motor de inferencia real de LeNet-5 en navegador usando TensorFlow.js (backend CPU).
 * Ejecuta un unico forward pass dual para obtener los 6 mapas de activacion post-ReLU
 * de `conv-1` (28x28x6) y las 10 probabilidades softmax finales sin fugas de memoria.
 */
export class LeNetBrowserEngine {
  private dualModel: tfLayers.LayersModel | null = null;
  private conv1Filters: Conv1FiltersSnapshot | null = null;

  public get isLoaded(): boolean {
    return this.dualModel !== null && this.conv1Filters !== null;
  }

  public async load(
    modelUrl: string | tf.io.IOHandler = "/models/lenet-5/model.json",
  ): Promise<void> {
    if (this.dualModel !== null) {
      this.dispose();
    }

    await tf.setBackend("cpu");
    await tf.ready();

    const loadedModel = await tfLayers.loadLayersModel(modelUrl);
    let dualModel: tfLayers.LayersModel | null = null;

    try {
      const conv1Layer = loadedModel.getLayer("conv-1");
      const conv1Weights = conv1Layer.getWeights();
      const kernelTensor = conv1Weights[0];
      const biasTensor = conv1Weights[1];

      if (kernelTensor === undefined || biasTensor === undefined) {
        throw new Error(
          'La capa "conv-1" no contiene los tensores esperados de kernel y bias.',
        );
      }

      const kernelData = kernelTensor.dataSync();
      const biasData = biasTensor.dataSync();

      if (
        kernelData.length !== CONV1_KERNEL_PIXELS * CONV1_FILTERS_COUNT ||
        biasData.length !== CONV1_FILTERS_COUNT
      ) {
        throw new Error(
          `Dimensiones inesperadas en "conv-1": kernel=${kernelData.length}, bias=${biasData.length}.`,
        );
      }

      const filters: Conv1FilterInfo[] = [];
      let globalMaxAbs = 0;

      for (let f = 0; f < CONV1_FILTERS_COUNT; f++) {
        const weights5x5 = new Float32Array(CONV1_KERNEL_PIXELS);
        let sumSq = 0;
        let maxAbsWeight = 0;

        for (let pos = 0; pos < CONV1_KERNEL_PIXELS; pos++) {
          // Layout [5, 5, 1, 6]: indice plano = (row * 5 + col) * 6 + f
          const w = kernelData[pos * CONV1_FILTERS_COUNT + f] ?? 0;
          weights5x5[pos] = w;
          sumSq += w * w;
          const absW = Math.abs(w);
          if (absW > maxAbsWeight) {
            maxAbsWeight = absW;
          }
        }

        if (maxAbsWeight > globalMaxAbs) {
          globalMaxAbs = maxAbsWeight;
        }

        filters.push({
          index: f,
          weights5x5,
          bias: biasData[f] ?? 0,
          l2Norm: Math.sqrt(sumSq),
          maxAbsWeight,
          roleLabel: CONV1_ROLE_LABELS[f] ?? `Filtro ${f + 1}`,
        });
      }

      const conv1Output = asSingleSymbolicTensor(conv1Layer.output, "conv-1");
      const finalOutput = asSingleSymbolicTensor(loadedModel.output, "output");

      const builtDualModel = tfLayers.model({
        inputs: loadedModel.inputs,
        outputs: [conv1Output, finalOutput],
      });
      dualModel = builtDualModel;

      // Warm-up silencioso sin fugas para que la primera inferencia del usuario sea inmediata
      tf.tidy(() => {
        const zeroInput = tf.zeros(
          [1, INPUT_SIZE, INPUT_SIZE, 1],
          "float32",
        );
        const warmOutputs = builtDualModel.predict(zeroInput);
        if (Array.isArray(warmOutputs)) {
          for (const tensor of warmOutputs) {
            tensor.dataSync();
          }
        } else {
          warmOutputs.dataSync();
        }
      });

      this.dualModel = builtDualModel;
      this.conv1Filters = { filters, globalMaxAbs };
    } catch (error) {
      if (dualModel !== null) {
        dualModel.dispose();
      } else {
        loadedModel.dispose();
      }
      throw error;
    }
  }

  public getConv1Filters(): Conv1FiltersSnapshot {
    if (this.conv1Filters === null) {
      throw new Error(
        "El modelo LeNet-5 aun no ha sido cargado. Llama a `await engine.load()` primero.",
      );
    }
    return this.conv1Filters;
  }

  public predict(input28x28: Float32Array): LeNetPrediction {
    if (this.dualModel === null) {
      throw new Error(
        "El modelo LeNet-5 aun no ha sido cargado. Llama a `await engine.load()` primero.",
      );
    }

    if (input28x28.length !== INPUT_PIXELS) {
      throw new RangeError(
        `Se esperaba un Float32Array de longitud ${INPUT_PIXELS} (28x28), recibido ${input28x28.length}.`,
      );
    }

    const dualModel = this.dualModel;
    const startMs = performance.now();

    const { featureMaps, globalMaxActivation, probabilities } = tf.tidy(() => {
      const inputTensor = tf.tensor4d(
        input28x28,
        [1, INPUT_SIZE, INPUT_SIZE, 1],
        "float32",
      );
      const rawOutputs = dualModel.predict(inputTensor);

      if (!Array.isArray(rawOutputs) || rawOutputs.length !== 2) {
        throw new Error(
          "Salida inesperada del submodelo dual LeNet-5 (se esperaban 2 tensores).",
        );
      }

      const conv1Tensor = rawOutputs[0];
      const probsTensor = rawOutputs[1];
      if (conv1Tensor === undefined || probsTensor === undefined) {
        throw new Error(
          "Tensores de salida indefinidos en el submodelo dual LeNet-5.",
        );
      }

      const conv1Data = conv1Tensor.dataSync();
      const probsData = probsTensor.dataSync();

      const maps: Float32Array[] = [];
      let maxActivation = 0;

      for (let f = 0; f < CONV1_FILTERS_COUNT; f++) {
        const map = new Float32Array(INPUT_PIXELS);
        for (let pos = 0; pos < INPUT_PIXELS; pos++) {
          // Layout [1, 28, 28, 6]: indice plano = (row * 28 + col) * 6 + f
          const val = conv1Data[pos * CONV1_FILTERS_COUNT + f] ?? 0;
          map[pos] = val;
          if (val > maxActivation) {
            maxActivation = val;
          }
        }
        maps.push(map);
      }

      const probs: number[] = [];
      for (let c = 0; c < NUM_CLASSES; c++) {
        probs.push(probsData[c] ?? 0);
      }

      return {
        featureMaps: maps,
        globalMaxActivation: maxActivation,
        probabilities: probs,
      };
    });

    const inferenceTimeMs = performance.now() - startMs;

    let predictedDigit = 0;
    let confidence = probabilities[0] ?? 0;
    for (let c = 1; c < NUM_CLASSES; c++) {
      const p = probabilities[c] ?? 0;
      if (p > confidence) {
        confidence = p;
        predictedDigit = c;
      }
    }

    return {
      featureMaps,
      globalMaxActivation,
      probabilities,
      predictedDigit,
      confidence,
      inferenceTimeMs,
    };
  }

  public dispose(): void {
    const dual = this.dualModel;
    this.dualModel = null;
    this.conv1Filters = null;

    if (dual !== null) {
      dual.dispose();
    }
  }
}

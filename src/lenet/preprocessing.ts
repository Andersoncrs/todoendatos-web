/**
 * Preprocesamiento canonico de MNIST (LeCun et al., 1998):
 * Recorta el bounding box de la tinta, reescala preservando la relacion de aspecto
 * dentro de una caja de 20x20 px y centra el digito por centro de masa en una
 * cuadricula final de 28x28 px normalizada a [0.0, 1.0].
 */

export interface PreprocessedDigit {
  readonly tensor28x28: Float32Array;
  readonly previewUint8: Uint8ClampedArray;
  readonly hasInk: boolean;
  readonly boundingBox: { x: number; y: number; w: number; h: number } | null;
}

const MNIST_SIZE = 28;
const MNIST_PIXELS = MNIST_SIZE * MNIST_SIZE;
const INNER_BOX_SIZE = 20;
const TARGET_CENTER = (MNIST_SIZE - 1) / 2; // 13.5 en indices 0..27
const INK_LUMA_THRESHOLD = 12;
const INNER_INK_THRESHOLD = 0.02;
const SAFE_MARGIN_PX = 1;
const MIN_PEAK_FOR_CONTRAST_NORM = 0.05;
const CONTRAST_NORM_CEILING = 0.98;

function createEmptyResult(): PreprocessedDigit {
  const tensor28x28 = new Float32Array(MNIST_PIXELS);
  const previewUint8 = new Uint8ClampedArray(MNIST_PIXELS * 4);
  for (let i = 0; i < MNIST_PIXELS; i++) {
    previewUint8[i * 4 + 3] = 255;
  }
  return {
    tensor28x28,
    previewUint8,
    hasInk: false,
    boundingBox: null,
  };
}

function pixelLuminance(data: Uint8ClampedArray, byteOffset: number): number {
  const r = data[byteOffset] ?? 0;
  const g = data[byteOffset + 1] ?? 0;
  const b = data[byteOffset + 2] ?? 0;
  const a = data[byteOffset + 3] ?? 0;
  return (0.299 * r + 0.587 * g + 0.114 * b) * (a / 255);
}

function sampleBilinear(
  grid: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const fx = x - x0;
  const fy = y - y0;

  const at = (ix: number, iy: number): number => {
    if (ix < 0 || ix >= width || iy < 0 || iy >= height) {
      return 0;
    }
    return grid[iy * width + ix] ?? 0;
  };

  const top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx;
  const bottom = at(x0, y1) * (1 - fx) + at(x1, y1) * fx;
  return top * (1 - fy) + bottom * fy;
}

/**
 * Convierte el trazo dibujado en `sourceCanvas` (trazo claro sobre fondo oscuro o transparente)
 * en un tensor MNIST 28x28 normalizado en [0.0, 1.0] centrado por centro de masa.
 */
export function preprocessCanvasToMnist(
  sourceCanvas: HTMLCanvasElement,
): PreprocessedDigit {
  const width = sourceCanvas.width;
  const height = sourceCanvas.height;
  if (width <= 0 || height <= 0) {
    return createEmptyResult();
  }

  const srcCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  if (srcCtx === null) {
    return createEmptyResult();
  }

  const srcData = srcCtx.getImageData(0, 0, width, height).data;

  // 1. Detectar tinta y calcular bounding box
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const luma = pixelLuminance(srcData, (rowOffset + x) * 4);
      if (luma > INK_LUMA_THRESHOLD) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return createEmptyResult();
  }

  const bboxW = maxX - minX + 1;
  const bboxH = maxY - minY + 1;
  const boundingBox = { x: minX, y: minY, w: bboxW, h: bboxH };

  // 2. Reescalar la region recortada preservando la relacion de aspecto a caja 20x20
  const maxDim = Math.max(bboxW, bboxH);
  const scale = INNER_BOX_SIZE / maxDim;
  const scaledW = Math.max(1, bboxW * scale);
  const scaledH = Math.max(1, bboxH * scale);
  const drawX = (INNER_BOX_SIZE - scaledW) / 2;
  const drawY = (INNER_BOX_SIZE - scaledH) / 2;

  const boxCanvas = document.createElement("canvas");
  boxCanvas.width = INNER_BOX_SIZE;
  boxCanvas.height = INNER_BOX_SIZE;
  const boxCtx = boxCanvas.getContext("2d", { willReadFrequently: true });
  if (boxCtx === null) {
    return createEmptyResult();
  }

  boxCtx.fillStyle = "#000000";
  boxCtx.fillRect(0, 0, INNER_BOX_SIZE, INNER_BOX_SIZE);
  boxCtx.imageSmoothingEnabled = true;
  boxCtx.imageSmoothingQuality = "high";
  boxCtx.drawImage(
    sourceCanvas,
    minX,
    minY,
    bboxW,
    bboxH,
    drawX,
    drawY,
    scaledW,
    scaledH,
  );

  const boxData = boxCtx.getImageData(
    0,
    0,
    INNER_BOX_SIZE,
    INNER_BOX_SIZE,
  ).data;

  // 3. Extraer intensidades [0, 1], centro de masa y limites activos en la caja 20x20
  const boxGray = new Float32Array(INNER_BOX_SIZE * INNER_BOX_SIZE);
  let totalMass = 0;
  let weightedX = 0;
  let weightedY = 0;
  let inkMinX = INNER_BOX_SIZE - 1;
  let inkMaxX = 0;
  let inkMinY = INNER_BOX_SIZE - 1;
  let inkMaxY = 0;
  let foundBoxInk = false;

  for (let y = 0; y < INNER_BOX_SIZE; y++) {
    for (let x = 0; x < INNER_BOX_SIZE; x++) {
      const idx = y * INNER_BOX_SIZE + x;
      const intensity = Math.max(
        0,
        Math.min(1, pixelLuminance(boxData, idx * 4) / 255),
      );
      boxGray[idx] = intensity;
      if (intensity > 0) {
        totalMass += intensity;
        weightedX += x * intensity;
        weightedY += y * intensity;
      }
      if (intensity > INNER_INK_THRESHOLD) {
        foundBoxInk = true;
        if (x < inkMinX) inkMinX = x;
        if (x > inkMaxX) inkMaxX = x;
        if (y < inkMinY) inkMinY = y;
        if (y > inkMaxY) inkMaxY = y;
      }
    }
  }

  if (totalMass <= 0) {
    return createEmptyResult();
  }

  if (!foundBoxInk) {
    inkMinX = 0;
    inkMaxX = INNER_BOX_SIZE - 1;
    inkMinY = 0;
    inkMaxY = INNER_BOX_SIZE - 1;
  }

  // 4. Desplazar al centro de masa (13.5, 13.5) dentro de 28x28 con clamping seguro
  const cx = weightedX / totalMass;
  const cy = weightedY / totalMass;

  const rawShiftX = TARGET_CENTER - cx;
  const rawShiftY = TARGET_CENTER - cy;

  const minShiftX = SAFE_MARGIN_PX - inkMinX;
  const maxShiftX = MNIST_SIZE - 1 - SAFE_MARGIN_PX - inkMaxX;
  const minShiftY = SAFE_MARGIN_PX - inkMinY;
  const maxShiftY = MNIST_SIZE - 1 - SAFE_MARGIN_PX - inkMaxY;

  const shiftX = Math.max(minShiftX, Math.min(maxShiftX, rawShiftX));
  const shiftY = Math.max(minShiftY, Math.min(maxShiftY, rawShiftY));

  const tensor28x28 = new Float32Array(MNIST_PIXELS);
  let maxVal = 0;

  for (let y = 0; y < MNIST_SIZE; y++) {
    const srcY = y - shiftY;
    for (let x = 0; x < MNIST_SIZE; x++) {
      const srcX = x - shiftX;
      const val = sampleBilinear(
        boxGray,
        INNER_BOX_SIZE,
        INNER_BOX_SIZE,
        srcX,
        srcY,
      );
      const clamped = val > 0 ? Math.min(1, val) : 0;
      tensor28x28[y * MNIST_SIZE + x] = clamped;
      if (clamped > maxVal) {
        maxVal = clamped;
      }
    }
  }

  if (maxVal <= 0) {
    return createEmptyResult();
  }

  // 5. Reescalado limpio de contraste si el downsampling atenuo picos de tinta valida
  if (maxVal > MIN_PEAK_FOR_CONTRAST_NORM && maxVal < CONTRAST_NORM_CEILING) {
    const gain = 1 / maxVal;
    for (let i = 0; i < MNIST_PIXELS; i++) {
      const scaled = (tensor28x28[i] ?? 0) * gain;
      tensor28x28[i] = scaled >= 1 ? 1 : scaled;
    }
  }

  // Construir ImageData RGBA para el mini visor 28x28
  const previewUint8 = new Uint8ClampedArray(MNIST_PIXELS * 4);
  for (let i = 0; i < MNIST_PIXELS; i++) {
    const byteVal = Math.round((tensor28x28[i] ?? 0) * 255);
    const offset = i * 4;
    previewUint8[offset] = byteVal;
    previewUint8[offset + 1] = byteVal;
    previewUint8[offset + 2] = byteVal;
    previewUint8[offset + 3] = 255;
  }

  return {
    tensor28x28,
    previewUint8,
    hasInk: true,
    boundingBox,
  };
}

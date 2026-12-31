const MODEL_LABELS = new Map<string, string>([
  ["yolo11n.pt", "YOLO11n"],
  ["yolov8n.pt", "YOLOv8n"],
  ["yolo11m.pt", "YOLO11m"],
]);

export const modelLabel = (model: string) => MODEL_LABELS.get(model) ?? model.replace(/\.pt$/, "");

export const humanize = (value: string) => value.replaceAll("_", " ");

export const CM_PER_INCH = 2.54;

export const cmToInches = (cm: number) => cm / CM_PER_INCH;

export const inchesToCm = (inches: number) => inches * CM_PER_INCH;

/** One decimal place at most, with no trailing `.0`: `40`, `13.4`, `45.7`. */
export const formatMeasure = (value: number) =>
  Number.isInteger(value) ? `${value}` : value.toFixed(1);

export const formatInches = (inches: number) => `${formatMeasure(inches)} in`;

export const formatCm = (cm: number) => `${formatMeasure(cm)} cm`;

export const formatGb = (mb: number) => (mb / 1024).toFixed(1);

export const formatBytes = (bytes: number) =>
  bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} KB` : `${Math.round(bytes / 1e6)} MB`;

export const formatRate = (rate: number | null | undefined) =>
  rate === null || rate === undefined ? "–" : `${Math.round(rate * 1000) / 10}%`;

export const formatConf = (conf: number | null | undefined) =>
  conf === null || conf === undefined ? "–" : conf.toFixed(2);

export const formatMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;

export const formatSigned = (value: number, digits = 1) =>
  `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

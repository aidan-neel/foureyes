const MODEL_LABELS = new Map<string, string>([
  ["yolo11n.pt", "YOLO11n"],
  ["yolov8n.pt", "YOLOv8n"],
  ["yolo11m.pt", "YOLO11m"],
]);

export const modelLabel = (model: string) => MODEL_LABELS.get(model) ?? model.replace(/\.pt$/, "");

export const humanize = (value: string) => value.replaceAll("_", " ");

export const formatGb = (mb: number) => (mb / 1024).toFixed(1);

export const formatRate = (rate: number | null | undefined) =>
  rate === null || rate === undefined ? "–" : `${Math.round(rate * 1000) / 10}%`;

export const formatConf = (conf: number | null | undefined) =>
  conf === null || conf === undefined ? "–" : conf.toFixed(2);

export const formatMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;

export const formatSigned = (value: number, digits = 1) =>
  `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

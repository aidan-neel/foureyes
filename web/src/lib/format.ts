import type { GalleryPatch } from "../api/photoreal-schema";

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

const MOUNT_LABELS: Record<string, string> = {
  poster_handheld: "handheld board",
  poster_wall: "wall poster",
  v1: "shirt print",
  v4: "shirt print",
  v5: "shirt print",
  cloth_v1: "hanging banner",
  cloth_v2: "hanging banner",
};

export const physicalLabel = (
  patch: Pick<GalleryPatch, "physical_side_cm" | "media" | "render_mode">,
) => {
  const side = patch.physical_side_cm;
  const size =
    patch.media === "paper"
      ? `${Math.round(side / 2.54)} × ${Math.round(side / 2.54)} in`
      : `${Math.round(side)} × ${Math.round(side)} cm`;
  const medium = patch.media === "paper" ? "matte paper" : "cloth";
  const mount = MOUNT_LABELS[patch.render_mode] ?? humanize(patch.render_mode);

  return `${size} · ${medium} · ${mount}`;
};

export const formatGb = (mb: number) => (mb / 1024).toFixed(1);

export const formatRate = (rate: number | null | undefined) =>
  rate === null || rate === undefined ? "–" : `${Math.round(rate * 1000) / 10}%`;

export const formatConf = (conf: number | null | undefined) =>
  conf === null || conf === undefined ? "–" : conf.toFixed(2);

export const formatMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;

export const formatSigned = (value: number, digits = 1) =>
  `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

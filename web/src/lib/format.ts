import type {
  Backend,
  Dust2Character,
  Lighting,
  PatchMode,
  PosterMount,
  SceneLabel,
  SimModel,
  Staging,
  SurfaceType,
  WorldScene,
} from "../api/schema";

export const MODE_LABELS: Record<PatchMode, string> = {
  fni: "FNI",
  fpi: "FPI",
  misclassify: "Misclass",
};

export const BACKEND_LABELS: Record<Backend, string> = {
  "3d_world": "3D-World",
  phys3d_eot: "Epson 3D EoT",
  "2d_eot": "2D-EoT",
};

export const WORLD_LABELS: Record<WorldScene, string> = {
  dust2_a_site: "Dust II · A-Site",
  dust2_a_long: "Dust II · A-Long",
  dust2_catwalk: "Dust II · Catwalk",
  dust2_ramp: "Dust II · A-Ramp",
  dust2_goose: "Dust II · Goose",
  outdoor_street: "Street",
  indoor_office: "Office",
  courtyard: "Courtyard",
  composite_world: "COCO Composite",
};

export const CHARACTER_LABELS: Record<Dust2Character, string> = {
  t_phoenix: "Phoenix",
  ct_sas: "SAS",
  t_number_k: "No. K",
  t_enforcer: "Enforcer",
};

export const isDust2World = (world: WorldScene) => world.startsWith("dust2_");

export const SURFACE_LABELS: Record<SurfaceType, string> = {
  cloth_fold: "Cloth Fold",
  rigid_board: "Rigid Board",
  curved_panel: "Curved Panel",
};

export const LIGHTING_LABELS: Record<Lighting, string> = {
  sunny_direct: "Sunny",
  oblique_shadow: "Shadow",
  indoor_warm: "Indoor",
  overcast_cool: "Overcast",
};

export const MODEL_LABELS: Record<SimModel, string> = {
  "yolo11n.pt": "11n",
  "yolov8n.pt": "v8n",
  "yolo11m.pt": "11m",
};

export const STAGING_LABELS: Record<Staging, string> = {
  agent: "Agent Shirt",
  poster: "Poster",
};

export const MOUNT_LABELS: Record<PosterMount, string> = {
  easel_flat: "Easel Flat",
  easel_bowed: "Easel Bowed",
  wall_lean: "Wall Lean",
};

const MODEL_NAMES = new Map<string, string>(Object.entries(MODEL_LABELS));

export const modelLabel = (model: string) => MODEL_NAMES.get(model) ?? model.replace(/\.pt$/, "");

export const SCENE_LABEL_NAMES: Record<SceneLabel, string> = {
  adversarial_patch: "Adversarial",
  benign_overlay: "Benign",
  clean_scene: "Clean",
};

export const shortSuite = (label: string) => label.replace(/\s*\(.*\)\s*$/, "");

export const humanize = (value: string) => value.replaceAll("_", " ");

export const formatGb = (mb: number) => (mb / 1024).toFixed(1);

export const formatRate = (rate: number | null | undefined) =>
  rate === null || rate === undefined ? "–" : `${Math.round(rate * 1000) / 10}%`;

export const formatPercent = (percent: number) => `${percent.toFixed(1)}%`;

export const formatConf = (conf: number | null | undefined) =>
  conf === null || conf === undefined ? "–" : conf.toFixed(2);

export const formatLoss = (loss: number) => loss.toFixed(3);

export const formatMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;

export const formatCm = (width: number, height: number) =>
  `${Math.round(width)}×${Math.round(height)} cm`;

export const formatSigned = (value: number, digits = 1) =>
  `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

export const pngDataUrl = (b64: string) =>
  b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;

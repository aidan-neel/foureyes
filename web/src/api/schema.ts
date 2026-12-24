import { z } from "zod";

const rate = z.number().nullable();

export const healthSchema = z.object({
  status: z.string(),
  gpu_available: z.boolean(),
  gpu_name: z.string(),
  vram_used_mb: z.number(),
  vram_total_mb: z.number(),
  models_loaded: z.boolean(),
  busy: z.boolean(),
});
export type Health = z.infer<typeof healthSchema>;

const recipeSchema = z.object({
  gate_fpr: z.number(),
  dilation_px: z.number(),
  fill: z.string(),
  suppress_inside: z.boolean(),
});
export type Recipe = z.infer<typeof recipeSchema>;

const frozenDetectorSchema = z.object({
  name: z.string(),
  operating_points: z.array(
    z.object({
      target_fpr: z.number(),
      threshold: z.number(),
      val_tpr: z.number(),
      val_fpr: z.number(),
    }),
  ),
  val_auroc: rate,
  val_mean_iou: rate,
  val_positives: z.number(),
  val_negatives: z.number(),
});

const detectorMetricsSchema = z.object({
  detector: z.string(),
  positives: z.number(),
  negatives: z.number(),
  negatives_from: z.string(),
  auroc: rate,
  tpr: z.record(z.string(), rate),
  fpr: z.record(z.string(), rate),
  mean_iou_positives: rate,
  mean_iou_flagged_positives: rate,
  shortcut_auroc_benign_vs_clean: rate,
  groups: z.record(z.string(), z.object({ count: z.number(), flagged_rate: z.number() })),
});
export type DetectorMetrics = z.infer<typeof detectorMetricsSchema>;

const attackMetricsSchema = z.object({
  model: z.string(),
  positives: z.number(),
  clean_rate: z.number(),
  attacked_rate: z.number(),
  defended_rate: z.number(),
  defended_clean_rate: z.number(),
  recovery: rate,
  effective: z.number(),
  effective_fixed: rate,
});
export type AttackMetrics = z.infer<typeof attackMetricsSchema>;

const cleanCostSchema = z.object({
  model: z.string(),
  images: z.number(),
  flagged_rate: z.number(),
  detections_before: z.number(),
  detections_after: z.number(),
  person_before: z.number(),
  person_after: z.number(),
  map50_before: rate,
  map50_after: rate,
  person_ap50_before: rate,
  person_ap50_after: rate,
});
export type CleanCost = z.infer<typeof cleanCostSchema>;

const recipeResultSchema = z.object({
  recipe: recipeSchema,
  frozen: z.boolean(),
  fni: z.array(attackMetricsSchema),
  fpi: z.array(attackMetricsSchema),
  negatives_cost: z.array(cleanCostSchema),
  negative_flagged_rate: rate,
});
export type RecipeResult = z.infer<typeof recipeResultSchema>;

const defenseSuiteSchema = z.object({
  suite: z.string(),
  sizes: z.record(z.string(), z.number()),
  detection: z.array(detectorMetricsSchema),
  mitigation: z.object({ scored_utc: z.string(), results: z.array(recipeResultSchema) }).nullable(),
  figure_url: z.string().nullable(),
});
export type DefenseSuite = z.infer<typeof defenseSuiteSchema>;

const defenseRunSchema = z.object({
  run: z.string(),
  label: z.string(),
  frozen: z.object({
    frozen_utc: z.string(),
    git_head: z.string(),
    git_dirty: z.boolean(),
    calibration_suite: z.string(),
    checkpoints: z.record(z.string(), z.string()),
    primary_detector: z.string(),
    detectors: z.record(z.string(), frozenDetectorSchema),
    mitigation: recipeSchema,
  }),
  train: z.object({
    selected_variant: z.string(),
    selected_epoch: z.number(),
    gpu_seconds: rate,
    peak_vram_gb: rate,
  }),
  manifest_splits: z.record(z.string(), z.number()),
  coco_partition: z.record(z.string(), z.number()),
  suites: z.array(defenseSuiteSchema),
  notes: z.array(z.object({ section: z.string(), items: z.array(z.string()) })),
  report_url: z.string().nullable(),
});
export type DefenseRun = z.infer<typeof defenseRunSchema>;

export const defenseSchema = z.object({ runs: z.array(defenseRunSchema) });
export type Defense = z.infer<typeof defenseSchema>;

export const LIVE_VERSIONS = ["v14", "v13", "v12", "v8", "v7", "v6", "v5", "v4", "v3"] as const;
export type LiveVersion = (typeof LIVE_VERSIONS)[number];

export const LIVE_MODES = ["cascade", "fast", "haiku"] as const;
export type LiveMode = (typeof LIVE_MODES)[number];

export const LIVE_GATES = ["recall", "strict"] as const;
export type LiveGate = (typeof LIVE_GATES)[number];

export const LIVE_FILLS = ["gray", "svd80", "bleed", "blur", "telea"] as const;
export type LiveFill = (typeof LIVE_FILLS)[number];

export const HEATMAP_STYLES = ["ember", "spectral", "contour", "phosphor"] as const;
export type HeatmapStyle = (typeof HEATMAP_STYLES)[number];

const liveDetectionSchema = z.object({
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
  confidence: z.number(),
  class_id: z.number(),
  class_name: z.string(),
});
export type LiveDetection = z.infer<typeof liveDetectionSchema>;

const liveDownloadFileSchema = z.object({
  id: z.string(),
  filename: z.string(),
  label: z.string(),
  size_bytes: z.number(),
  url: z.string(),
});
export type LiveDownloadFile = z.infer<typeof liveDownloadFileSchema>;

export const liveVersionInfoSchema = z.object({
  id: z.enum(LIVE_VERSIONS),
  label: z.string(),
  frozen_utc: z.string().nullable(),
  git_head: z.string().nullable(),
  thr_at_1: z.number(),
  thr_at_5: z.number(),
  fast_thr_at_1: z.number(),
  fast_thr_at_5: z.number(),
  has_haiku: z.boolean().default(false),
  haiku_thr_at_1: z.number().nullable().optional(),
  haiku_thr_at_5: z.number().nullable().optional(),
});
export type LiveVersionInfo = z.infer<typeof liveVersionInfoSchema>;

export const liveDefenseStatusSchema = z.object({
  ready: z.boolean(),
  frozen_utc: z.string().nullable(),
  git_head: z.string().nullable(),
  thr_at_1: z.number().nullable(),
  thr_at_5: z.number().nullable(),
  default_gate: z.enum(LIVE_GATES),
  default_fill: z.enum(LIVE_FILLS),
  default_dilation_px: z.number(),
  default_pixel_threshold: z.number(),
  models_loaded: z.boolean(),
  device: z.string(),
  error: z.string().nullable(),
  downloads: z.array(liveDownloadFileSchema).default([]),
  default_version: z.enum(LIVE_VERSIONS).nullable().optional(),
  active_version: z.enum(LIVE_VERSIONS).nullable().optional(),
  available_versions: z.array(liveVersionInfoSchema).default([]),
});
export type LiveDefenseStatus = z.infer<typeof liveDefenseStatusSchema>;

export const rtspStatusSchema = z.object({
  active: z.boolean(),
  url_redacted: z.string().nullable(),
  frame_count: z.number(),
  error: z.string().nullable(),
});
export type RtspStatus = z.infer<typeof rtspStatusSchema>;

export const rtspStopSchema = z.object({ stopped: z.boolean() });

const jpegDataUrl = z.string().startsWith("data:image/jpeg;base64,");

const trackedBoxSchema = z.object({
  track_id: z.number(),
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
  vx: z.number(),
  vy: z.number(),
  peak_prob: z.number(),
  area_px: z.number(),
  state: z.enum(["tentative", "confirmed", "coasting"]),
});
export type TrackedPatchBox = z.infer<typeof trackedBoxSchema>;

export const TRACK_STATES = ["clean", "tentative", "confirmed", "coasting"] as const;
export type TrackState = (typeof TRACK_STATES)[number];

export const liveXRaySchema = z.object({
  supported: z.boolean(),
  fused_score: z.number(),
  rgb_score: z.number(),
  yolo_score: z.number().nullable().optional(),
  forensic_score: z.number().nullable().optional(),
  rgb_peak: z.number(),
  yolo_peak: z.number().nullable().optional(),
  forensic_peak: z.number().nullable().optional(),
  rgb_share: z.number(),
  yolo_share: z.number(),
  forensic_share: z.number(),
  fusion_boost: z.number(),
  dominant_branch: z.string(),
  cascade_used_secondary: z.boolean().nullable().optional(),
  composite_jpeg_b64: jpegDataUrl,
  rgb_jpeg_b64: jpegDataUrl,
  yolo_jpeg_b64: jpegDataUrl.nullable().optional(),
  forensic_jpeg_b64: jpegDataUrl.nullable().optional(),
});
export type LiveXRayPayload = z.infer<typeof liveXRaySchema>;

export const liveFrameResponseSchema = z.object({
  version: z.enum(LIVE_VERSIONS).optional(),
  score: z.number(),
  threshold: z.number(),
  flagged: z.boolean(),
  gate: z.enum(LIVE_GATES),
  mode: z.enum(LIVE_MODES),
  fill: z.enum(LIVE_FILLS),
  heatmap_style: z.enum(HEATMAP_STYLES).optional(),
  dilation_px: z.number(),
  pixel_threshold: z.number(),
  mask_pixels: z.number(),
  mask_frac: z.number(),
  latency_ms: z.number(),
  before_detections: z.array(liveDetectionSchema),
  after_detections: z.array(liveDetectionSchema),
  rescued_detections: z.array(liveDetectionSchema).default([]),
  suppressed_detections: z.array(liveDetectionSchema).default([]),
  cascade_used_secondary: z.boolean().nullable().optional(),
  before_jpeg_b64: jpegDataUrl,
  heatmap_jpeg_b64: jpegDataUrl,
  after_jpeg_b64: jpegDataUrl,
  raw_score: z.number().nullable().optional(),
  raw_flagged: z.boolean().nullable().optional(),
  track_state: z.enum(TRACK_STATES).optional(),
  tracked_boxes: z.array(trackedBoxSchema).default([]),
  alert_confirmed: z.boolean().optional(),
  stabilizer_ms: z.number().optional(),
  xray: liveXRaySchema.nullable().optional(),
});
export type LiveFrameResponse = z.infer<typeof liveFrameResponseSchema>;

export const liveResetResponseSchema = z.object({ reset: z.boolean() });
export type LiveResetResponse = z.infer<typeof liveResetResponseSchema>;

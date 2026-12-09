import { z } from "zod";

export const PATCH_MODES = ["fni", "fpi", "misclassify"] as const;
export const BACKENDS = ["3d_world", "phys3d_eot", "2d_eot"] as const;
export const WORLD_SCENES = [
  "dust2_a_site",
  "dust2_a_long",
  "dust2_catwalk",
  "dust2_ramp",
  "dust2_goose",
  "outdoor_street",
  "indoor_office",
  "courtyard",
  "composite_world",
] as const;
export const DUST2_CHARACTERS = ["t_phoenix", "ct_sas", "t_number_k", "t_enforcer"] as const;
export const SURFACE_TYPES = ["cloth_fold", "rigid_board", "curved_panel"] as const;
export const LIGHTINGS = [
  "sunny_direct",
  "oblique_shadow",
  "indoor_warm",
  "overcast_cool",
] as const;
export const SIM_MODELS = ["yolo11n.pt", "yolov8n.pt", "yolo11m.pt"] as const;
export const STAGINGS = ["agent", "poster"] as const;
export const POSTER_MOUNTS = ["easel_flat", "easel_bowed", "wall_lean"] as const;
export const SPLITS = ["train", "val", "test"] as const;
export const SCENE_LABELS = ["adversarial_patch", "benign_overlay", "clean_scene"] as const;

export type PatchMode = (typeof PATCH_MODES)[number];
export type Backend = (typeof BACKENDS)[number];
export type WorldScene = (typeof WORLD_SCENES)[number];
export type Dust2Character = (typeof DUST2_CHARACTERS)[number];
export type SurfaceType = (typeof SURFACE_TYPES)[number];
export type Lighting = (typeof LIGHTINGS)[number];
export type SimModel = (typeof SIM_MODELS)[number];
export type Staging = (typeof STAGINGS)[number];
export type PosterMount = (typeof POSTER_MOUNTS)[number];
export type Split = (typeof SPLITS)[number];
export type SceneLabel = (typeof SCENE_LABELS)[number];

const rate = z.number().nullable();

export const healthSchema = z.object({
  status: z.string(),
  gpu_available: z.boolean(),
  gpu_name: z.string(),
  vram_used_mb: z.number(),
  vram_total_mb: z.number(),
  sim_loaded: z.boolean(),
  busy: z.boolean(),
});
export type Health = z.infer<typeof healthSchema>;

export const unloadSchema = z.object({ unloaded: z.boolean() });

const fpiBenchSchema = z.object({
  range: z.enum(["near", "far"]),
  json_url: z.string(),
  scenes: z.number(),
  spp: z.number(),
  primary_hit_rate: z.number(),
  hit_rate: z.record(z.string(), z.number()),
  control_hit_rate: z.record(z.string(), z.number()),
  mean_on_poster_conf: z.record(z.string(), z.number()),
  per_mount_hits: z.record(z.string(), z.record(z.string(), z.number())),
});
export type FpiBench = z.infer<typeof fpiBenchSchema>;

export const patchSchema = z.object({
  id: z.string(),
  suite: z.string(),
  suite_label: z.string(),
  preset: z.string(),
  name: z.string(),
  mode: z.enum(PATCH_MODES),
  backend: z.enum(BACKENDS),
  target_class: z.string(),
  asr_yolo11n: rate,
  asr_yolov8n: rate,
  mean_conf_yolo11n: rate,
  mean_conf_yolov8n: rate,
  full_world_asr_yolo11n: rate,
  full_world_asr_yolov8n: rate,
  tv_loss: z.number(),
  nps_loss: z.number(),
  printability: z.number(),
  physical_width_cm: z.number(),
  physical_height_cm: z.number(),
  print_dpi: z.number(),
  raw_url: z.string(),
  print_url: z.string(),
  has_print_ready: z.boolean(),
  print_sheet_urls: z.array(z.string()),
  fpi_bench: z.array(fpiBenchSchema),
  side_by_side_urls: z.array(z.string()),
  grid_url: z.string().nullable(),
  full_world_grid_url: z.string().nullable(),
});
export type Patch = z.infer<typeof patchSchema>;

export const patchesSchema = z.object({ patches: z.array(patchSchema) });

export const detectionSchema = z.object({
  class_id: z.number(),
  class_name: z.string(),
  confidence: z.number(),
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
});
export type Detection = z.infer<typeof detectionSchema>;

export interface RenderRequest {
  readonly patch_id: string;
  readonly world_scene: WorldScene;
  readonly character?: Dust2Character;
  readonly surface_type: SurfaceType;
  readonly lighting: Lighting;
  readonly distance_m: number;
  readonly azimuth_deg: number;
  readonly elevation_deg: number;
  readonly spp: number;
  readonly model: SimModel;
  readonly seed: number;
  readonly staging: Staging;
  readonly mount: PosterMount;
}

export const renderResponseSchema = z.object({
  patch_id: z.string(),
  model: z.string(),
  world_scene: z.string(),
  character: z.string().optional(),
  staging: z.enum(STAGINGS),
  mount: z.enum(POSTER_MOUNTS),
  surface_type: z.string(),
  lighting: z.string(),
  distance_m: z.number(),
  azimuth_deg: z.number(),
  elevation_deg: z.number(),
  spp: z.number(),
  elapsed_ms: z.number(),
  patch_box: z.array(z.number()),
  target_box: z.array(z.number()).nullable(),
  clean_image_b64: z.string(),
  patched_image_b64: z.string(),
  clean_annotated_b64: z.string(),
  patched_annotated_b64: z.string(),
  clean_detections: z.array(detectionSchema),
  patched_detections: z.array(detectionSchema),
});
export type RenderResponse = z.infer<typeof renderResponseSchema>;

const modelMetricsSchema = z.object({
  model_name: z.string(),
  samples_evaluated: z.number(),
  clean_detection_rate: z.number(),
  patched_detection_rate: z.number(),
  attack_success_rate: z.number(),
  mean_clean_conf: z.number(),
  mean_patched_conf: z.number(),
  mean_conf_delta: z.number(),
  full_world_asr: rate.optional(),
  full_world_mean_conf: rate.optional(),
});

const benchReportSchema = z.object({
  patch_name: z.string(),
  mode: z.enum(PATCH_MODES),
  target_class_name: z.string(),
  tv_loss: z.number(),
  nps_loss: z.number(),
  per_model: z.record(z.string(), modelMetricsSchema),
});
export type BenchReport = z.infer<typeof benchReportSchema>;

const comparisonSchema = z.object({
  preset_name: z.string(),
  mode: z.enum(PATCH_MODES),
  baseline_2d: benchReportSchema,
  trained_3d: benchReportSchema,
  primary_model: z.string(),
  asr_gain_3d_over_2d: z.number(),
  conf_delta_gain_3d_over_2d: z.number(),
});
export type Comparison = z.infer<typeof comparisonSchema>;

export const suiteSchema = z.object({
  suite: z.string(),
  label: z.string(),
  train_steps: z.number(),
  batch_size: z.number(),
  train_models: z.array(z.string()),
  eval_models: z.array(z.string()),
  eval_samples: z.number(),
  eval_spp: z.number(),
  comparisons: z.array(comparisonSchema),
  charts: z.record(z.string(), z.string()),
});
export type Suite = z.infer<typeof suiteSchema>;

const cell = z
  .union([z.string(), z.number(), z.null()])
  .transform((value) => (value === null ? "" : String(value)));

export const hillclimbRowSchema = z.object({
  round: cell,
  subsystem: cell,
  hypothesis: cell,
  source: cell,
  before: cell,
  after: cell,
  delta: cell,
  tests: cell,
  verdict: cell,
  commit: cell,
  note: cell,
});
export type HillclimbRow = z.infer<typeof hillclimbRowSchema>;

export const benchmarksSchema = z.object({
  suites: z.array(suiteSchema),
  hillclimb_log: z.array(hillclimbRowSchema),
});
export type Benchmarks = z.infer<typeof benchmarksSchema>;

export const datasetItemSchema = z.object({
  sample_id: z.string(),
  split: z.enum(SPLITS),
  is_adversarial: z.boolean(),
  label: z.enum(SCENE_LABELS),
  patch_id: z.string().nullable(),
  attack_mode: z.enum(PATCH_MODES).nullable(),
  target_class_name: z.string().nullable(),
  world_scene: z.string(),
  surface_type: z.string().nullable(),
  lighting: z.string(),
  distance_m: z.number(),
  azimuth_deg: z.number(),
  elevation_deg: z.number(),
  image_url: z.string(),
  clean_url: z.string().nullable(),
  mask_url: z.string().nullable(),
  patch_box_xyxy: z.array(z.number()).nullable(),
  patch_area_frac: z.number(),
  clean_target_dets: z.number(),
  patched_target_dets: z.number(),
  attack_succeeded: z.boolean().nullable(),
});
export type DatasetItem = z.infer<typeof datasetItemSchema>;

export const datasetSchema = z.object({
  available: z.boolean(),
  dataset_name: z.string(),
  version: z.string(),
  patch_count: z.number(),
  benign_texture_count: z.number(),
  split_disjoint_verified: z.boolean(),
  scene_counts: z.record(z.string(), z.number()),
  classes: z.array(z.string()),
  total: z.number(),
  page: z.number(),
  page_size: z.number(),
  items: z.array(datasetItemSchema),
});
export type Dataset = z.infer<typeof datasetSchema>;

export interface DatasetQuery {
  readonly split: Split | null;
  readonly label: SceneLabel | null;
  readonly mode: PatchMode | null;
  readonly targetClass: string | null;
  readonly page: number;
  readonly pageSize: number;
}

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

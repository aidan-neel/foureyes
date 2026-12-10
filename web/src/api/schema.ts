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

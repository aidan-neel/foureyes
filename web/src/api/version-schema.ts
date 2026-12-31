import { z } from "zod";

const rate = z.number().min(0).max(1).optional().catch(undefined);

const suiteSchema = z.object({
  fixed_tpr_at_5: rate,
  fixed_fpr_at_5: rate,
  mean_recall: rate,
  mean_fpr: rate,
  cells: z
    .record(z.string(), z.object({ tpr_at_5: rate, recall: rate }))
    .optional()
    .catch(undefined),
});

const suitesSchema = z.record(z.string(), suiteSchema).optional().catch(undefined);

const benchSchema = z
  .object({
    p50_ms: z.number().optional(),
    clean_val: z.object({ p50_ms: z.number() }).optional(),
  })
  .optional()
  .catch(undefined);

/** Each version froze its operating points in its own shape, so every number may be missing. */
export const operatingPointsSchema = z.object({
  val: z.object({
    clean_coco_fpr_at_5: rate,
    bench: benchSchema,
    stress: suitesSchema,
    val_metrics: z
      .object({
        recall_at_5: rate,
        mean_auroc: rate,
        mean_iou: rate,
        clean_coco_fpr_at_5: rate,
      })
      .optional()
      .catch(undefined),
    dev_bundle: z
      .object({
        val: z.object({ tpr_at_5: rate, auroc: rate, mean_iou: rate, clean_coco_fpr: rate }),
        suites: suitesSchema,
      })
      .optional()
      .catch(undefined),
  }),
});
export type OperatingPoints = z.infer<typeof operatingPointsSchema>;
export type SuiteRates = z.infer<typeof suiteSchema>;

import type { OperatingPoints, SuiteRates } from "../../api/version-schema";

export const TESTS = [
  { id: "val_webcam_stress", label: "Webcam" },
  { id: "val_motion_stress", label: "Motion" },
  { id: "val_v11_blur_sweep", label: "Blur" },
  { id: "val_physical_stress", label: "Printed" },
] as const;

export interface VersionMetrics {
  readonly recall: number | undefined;
  readonly auroc: number | undefined;
  readonly iou: number | undefined;
  readonly falseAlarms: number | undefined;
  readonly latencyMs: number | undefined;
  readonly suites: Readonly<Record<string, SuiteRates>>;
}

export function versionMetrics({ val }: OperatingPoints): VersionMetrics {
  const { bench, dev_bundle: bundle, val_metrics: older } = val;
  return {
    recall: bundle?.val.tpr_at_5 ?? older?.recall_at_5,
    auroc: bundle?.val.auroc ?? older?.mean_auroc,
    iou: bundle?.val.mean_iou ?? older?.mean_iou,
    falseAlarms:
      bundle?.val.clean_coco_fpr ?? older?.clean_coco_fpr_at_5 ?? val.clean_coco_fpr_at_5,
    latencyMs: bench?.clean_val?.p50_ms ?? bench?.p50_ms,
    suites: bundle?.suites ?? val.stress ?? {},
  };
}

export const foundRate = (suite: SuiteRates | undefined) =>
  suite?.fixed_tpr_at_5 ?? suite?.mean_recall;

export const falseRate = (suite: SuiteRates | undefined) =>
  suite?.fixed_fpr_at_5 ?? suite?.mean_fpr;

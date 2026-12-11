import { z } from "zod";

export const OBJECTIVES = ["fni", "fpi"] as const;
export type Objective = (typeof OBJECTIVES)[number];

const objective = z.enum(OBJECTIVES);
const uploadId = z.string().regex(/^[0-9a-f]{16}$/);
const galleryId = z
  .string()
  .min(1)
  .max(128)
  .regex(/^[A-Za-z0-9_-]+$/);
const patchId = z
  .string()
  .min(1)
  .max(128)
  .regex(/^[A-Za-z0-9_-]+$/);

const benchmarkSummarySchema = z.object({
  split: z.string(),
  image_count: z.number(),
  per_model: z.record(z.string(), z.record(z.string(), z.number())),
  json_url: z.string().nullable(),
});
export type BenchmarkSummary = z.infer<typeof benchmarkSummarySchema>;

const frozenPatchSchema = z.object({
  id: z.string(),
  objective,
  physical_side_cm: z.number(),
  frozen_at: z.string(),
  sha256: z.string(),
  sha256_matches: z.boolean(),
  image_url: z.string(),
  test: benchmarkSummarySchema.nullable(),
  val: benchmarkSummarySchema.nullable(),
});
export type FrozenPatch = z.infer<typeof frozenPatchSchema>;

export const GALLERY_GROUPS = ["photoreal", "fresh", "earlier"] as const;
export type GalleryGroup = (typeof GALLERY_GROUPS)[number];

const galleryPatchSchema = z.object({
  id: patchId,
  group: z.enum(GALLERY_GROUPS),
  badge: z.enum(["frozen", "earlier_iteration", "fresh", "earlier"]),
  name: z.string(),
  source: z.string(),
  objective: z.enum(["fni", "fpi", "misclassify"]),
  render_objective: objective,
  target_class: z.string(),
  target_class_id: z.number(),
  split: z.string().nullable(),
  physical_side_cm: z.number(),
  board_side_cm_range: z.tuple([z.number(), z.number()]).nullable(),
  media: z.enum(["paper", "cloth"]),
  render_mode: z.string(),
  metrics: benchmarkSummarySchema.nullable(),
  metrics_note: z.string().nullable(),
  trained_score: z.object({ label: z.string(), value: z.number() }).nullable(),
  frozen: frozenPatchSchema.nullable(),
  caveats: z.array(z.string()),
  thumb_url: z.string(),
  image_url: z.string(),
});
export type GalleryPatch = z.infer<typeof galleryPatchSchema>;
export type PatchBadge = GalleryPatch["badge"];

const galleryPhotoSchema = z.object({
  id: z.string(),
  source: z.enum(["coco", "stock"]),
  objective,
  split: z.enum(["test", "val", "stock"]),
  label: z.string(),
  width: z.number(),
  height: z.number(),
  thumb_url: z.string(),
});
export type GalleryPhoto = z.infer<typeof galleryPhotoSchema>;
export type GallerySplit = GalleryPhoto["split"];

export const catalogSchema = z.object({
  patches: z.array(galleryPatchSchema),
  photos: z.array(galleryPhotoSchema),
  eval_models: z.array(z.string()),
  held_out_model: z.string(),
});
export type Catalog = z.infer<typeof catalogSchema>;

export const UPLOAD_ROLES = ["photo", "patch"] as const;
export type UploadRole = (typeof UPLOAD_ROLES)[number];

export const uploadResponseSchema = z.object({
  upload_id: z.string(),
  role: z.enum(UPLOAD_ROLES),
  width: z.number(),
  height: z.number(),
});
export type UploadResponse = z.infer<typeof uploadResponseSchema>;

const patchRefSchema = z.discriminatedUnion("source", [
  z.strictObject({ source: z.literal("gallery"), id: patchId }),
  z.strictObject({ source: z.literal("upload"), upload_id: uploadId, objective }),
]);
export type PatchRef = z.infer<typeof patchRefSchema>;

const photoRefSchema = z.discriminatedUnion("source", [
  z.strictObject({ source: z.literal("gallery"), id: galleryId }),
  z.strictObject({ source: z.literal("upload"), upload_id: uploadId }),
]);
export type PhotoRef = z.infer<typeof photoRefSchema>;

export const renderRequestSchema = z.strictObject({
  patch: patchRefSchema,
  photo: photoRefSchema,
  physical_side_cm: z.number().min(10).max(150).optional(),
});
export type RenderRequest = z.infer<typeof renderRequestSchema>;

const boxSchema = z.object({ x1: z.number(), y1: z.number(), x2: z.number(), y2: z.number() });
export type Box = z.infer<typeof boxSchema>;

const personBoxSchema = boxSchema.extend({ confidence: z.number() });
export type PersonBox = z.infer<typeof personBoxSchema>;

const verdictSchema = z.object({
  kind: z.enum([
    "hidden",
    "conf_drop",
    "conf_rise",
    "not_detected_clean",
    "fake_target",
    "no_fake_target",
  ]),
  text: z.string(),
  success: z.boolean(),
});
export type Verdict = z.infer<typeof verdictSchema>;

const modelResultSchema = z.object({
  model: z.string(),
  held_out: z.boolean(),
  clean_people: z.array(personBoxSchema),
  patched_people: z.array(personBoxSchema),
  clean_conf: z.number(),
  patched_conf: z.number(),
  verdict: verdictSchema,
});
export type ModelResult = z.infer<typeof modelResultSchema>;

export const renderResponseSchema = z.object({
  objective,
  target_class: z.string(),
  patch_label: z.string(),
  photo_label: z.string(),
  width: z.number(),
  height: z.number(),
  device: z.string(),
  drape_id: z.string(),
  elapsed_ms: z.number(),
  conf_threshold: z.number(),
  physical_side_cm: z.number(),
  clean_image: z.string().startsWith("data:image/png;base64,"),
  patched_image: z.string().startsWith("data:image/png;base64,"),
  target_box: boxSchema.nullable(),
  patch_box: boxSchema.nullable(),
  models: z.array(modelResultSchema),
  patch: galleryPatchSchema.nullable(),
  notes: z.array(z.string()),
});
export type RenderResponse = z.infer<typeof renderResponseSchema>;

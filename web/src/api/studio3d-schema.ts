import { z } from "zod";

export const studioDetectionSchema = z.object({
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
  confidence: z.number(),
  class_id: z.number(),
  class_name: z.string(),
});
export type StudioDetection = z.infer<typeof studioDetectionSchema>;

export const studioMitigationSummarySchema = z.object({
  before_count: z.number(),
  after_count: z.number(),
  suppressed_count: z.number(),
  rescued_count: z.number(),
  mask_frac: z.number(),
});
export type StudioMitigationSummary = z.infer<typeof studioMitigationSummarySchema>;

export const STUDIO_WORLD_IDS = [
  "dust2_a_site",
  "dust2_a_long",
  "dust2_catwalk",
  "dust2_ramp",
  "dust2_goose",
  "urban_plaza",
  "gallery_hallway",
  "tactical_warehouse",
] as const;
export type StudioWorldId = (typeof STUDIO_WORLD_IDS)[number];

export const STUDIO_MOUNT_IDS = [
  "easel_board",
  "wall_poster",
  "transit_lightbox",
  "hanging_banner",
] as const;
export type StudioMountId = (typeof STUDIO_MOUNT_IDS)[number];

export const STUDIO_LIGHTING_IDS = [
  "golden_hour",
  "high_noon",
  "overcast",
  "dusk_streetlamp",
  "gallery_spot",
  "night_alley",
  "dark_room",
  "flashlight_dark",
] as const;
export type StudioLightingId = (typeof STUDIO_LIGHTING_IDS)[number];

export const STUDIO_SURFACE_MODES = ["printed", "raw", "gray_control"] as const;
export type StudioSurfaceMode = (typeof STUDIO_SURFACE_MODES)[number];

export const STUDIO_QUALITY_TIERS = ["ultra", "balanced", "fast"] as const;
export type StudioQualityTier = (typeof STUDIO_QUALITY_TIERS)[number];

const vec3Schema = z.tuple([z.number(), z.number(), z.number()]);

export const studioCameraPoseSchema = z.object({
  position: vec3Schema,
  target: vec3Schema,
  up: vec3Schema.default([0, 1, 0]),
  vfov_deg: z.number().min(18).max(95),
  aperture_radius: z.number().min(0).max(0.08).default(0.009),
  focus_distance: z.number().min(0.4).max(30).optional(),
});
export type StudioCameraPose = z.infer<typeof studioCameraPoseSchema>;

export const studioWorldPresetSchema = z.object({
  id: z.enum(STUDIO_WORLD_IDS),
  label: z.string(),
  group: z.enum(["dust2", "architectural"]),
  description: z.string(),
  poster_position: vec3Schema,
  poster_facing_yaw_deg: z.number(),
  default_mount: z.enum(STUDIO_MOUNT_IDS),
  default_lighting: z.enum(STUDIO_LIGHTING_IDS),
  default_camera: studioCameraPoseSchema,
});
export type StudioWorldPreset = z.infer<typeof studioWorldPresetSchema>;

export const studioMountPresetSchema = z.object({
  id: z.enum(STUDIO_MOUNT_IDS),
  label: z.string(),
  default_bow_cm: z.number(),
  default_tilt_deg: z.number(),
});
export type StudioMountPreset = z.infer<typeof studioMountPresetSchema>;

export const studioLightingPresetSchema = z.object({
  id: z.enum(STUDIO_LIGHTING_IDS),
  label: z.string(),
  sun_elevation_deg: z.number(),
  sun_azimuth_deg: z.number(),
  sun_intensity: z.number(),
  ambient_intensity: z.number(),
  kelvin: z.number(),
  exposure: z.number(),
});
export type StudioLightingPreset = z.infer<typeof studioLightingPresetSchema>;

export const studioCatalogSchema = z.object({
  worlds: z.array(studioWorldPresetSchema),
  mounts: z.array(studioMountPresetSchema),
  lighting: z.array(studioLightingPresetSchema),
  eval_models: z.array(z.string()),
  assets: z.object({
    dust2_glb_url: z.string(),
    hdri_exr_url: z.string(),
    dust2_available: z.boolean(),
    hdri_available: z.boolean(),
  }),
});
export type StudioCatalog = z.infer<typeof studioCatalogSchema>;

export const studioPathTraceRequestSchema = z.object({
  patch_id: z.string().min(1).max(128).nullable(),
  world_id: z.enum(STUDIO_WORLD_IDS),
  mount_id: z.enum(STUDIO_MOUNT_IDS),
  lighting_id: z.enum(STUDIO_LIGHTING_IDS),
  surface_mode: z.enum(STUDIO_SURFACE_MODES).default("printed"),
  physical_side_cm: z.number().min(15).max(140).default(61),
  bow_cm: z.number().min(0).max(8).default(1.6),
  tilt_deg: z.number().min(-15).max(25).default(4),
  sun_elevation_deg: z.number().min(2).max(88),
  sun_azimuth_deg: z.number().min(-180).max(180),
  sun_intensity: z.number().min(0.02).max(6).default(2.6),
  kelvin: z.number().min(2200).max(10000).default(5400),
  exposure: z.number().min(0.15).max(2.4).default(1.0),
  camera: studioCameraPoseSchema,
  width: z.number().int().min(320).max(1280).default(768),
  height: z.number().int().min(240).max(1024).default(512),
  spp: z.number().int().min(8).max(128).default(32),
  include_gray_control: z.boolean().default(true),
  run_foureyes: z.boolean().default(true),
  eval_models: z.array(z.string()).default(["yolo11n.pt", "yolov8n.pt", "yolo11m.pt"]),
});
export type StudioPathTraceRequest = z.infer<typeof studioPathTraceRequestSchema>;

export const studioModelResultSchema = z.object({
  model: z.string(),
  detections: z.array(studioDetectionSchema),
  on_poster_conf: z.number(),
  person_count: z.number(),
});
export type StudioModelResult = z.infer<typeof studioModelResultSchema>;

export const studioFoureyesResultSchema = z.object({
  version: z.string(),
  flagged: z.boolean(),
  score: z.number(),
  threshold: z.number(),
  heatmap_data_url: z.string().nullable(),
  mitigated_data_url: z.string().nullable(),
  after_detections: z.array(studioDetectionSchema),
  mitigation: studioMitigationSummarySchema.nullable(),
  latency_ms: z.number(),
});
export type StudioFoureyesResult = z.infer<typeof studioFoureyesResultSchema>;

export const studioPathTraceResponseSchema = z.object({
  image_data_url: z.string(),
  gray_control_data_url: z.string().nullable(),
  width: z.number(),
  height: z.number(),
  spp: z.number(),
  render_ms: z.number(),
  poster_box: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  models: z.array(studioModelResultSchema),
  gray_models: z.array(studioModelResultSchema),
  foureyes: studioFoureyesResultSchema.nullable(),
});
export type StudioPathTraceResponse = z.infer<typeof studioPathTraceResponseSchema>;

export const studioDetectFrameResponseSchema = z.object({
  width: z.number(),
  height: z.number(),
  latency_ms: z.number(),
  models: z.array(studioModelResultSchema),
  foureyes: studioFoureyesResultSchema.nullable(),
});
export type StudioDetectFrameResponse = z.infer<typeof studioDetectFrameResponseSchema>;

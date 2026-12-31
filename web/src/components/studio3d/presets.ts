import type { GalleryPatch } from "../../api/photoreal-schema";
import type {
  StudioCatalog,
  StudioLightingPreset,
  StudioMountPreset,
  StudioWorldPreset,
} from "../../api/studio3d-schema";
import type { StudioSceneState } from "./studio-types";

export type SceneSettings = Omit<StudioSceneState, "patchImageUrl">;
export type ChangeScene = (change: Partial<SceneSettings>) => void;

export const lightingOf = (preset: StudioLightingPreset) => ({
  lightingId: preset.id,
  sunElevationDeg: preset.sun_elevation_deg,
  sunAzimuthDeg: preset.sun_azimuth_deg,
  sunIntensity: preset.sun_intensity,
  kelvin: preset.kelvin,
  exposure: preset.exposure,
});

export const mountOf = (preset: StudioMountPreset) => ({
  mountId: preset.id,
  bowCm: preset.default_bow_cm,
  tiltDeg: preset.default_tilt_deg,
});

export function worldOf(preset: StudioWorldPreset, catalog: StudioCatalog) {
  const mount =
    catalog.mounts.find((item) => item.id === preset.default_mount) ?? catalog.mounts[0];
  const light =
    catalog.lighting.find((item) => item.id === preset.default_lighting) ?? catalog.lighting[0];
  if (!mount || !light) throw new Error("The scene list is empty.");
  return { worldId: preset.id, ...mountOf(mount), ...lightingOf(light) };
}

export function firstScene(catalog: StudioCatalog, hasPatch: boolean): SceneSettings {
  const { worlds, assets } = catalog;
  const world =
    worlds.find((item) => item.group === "architectural" && !assets.dust2_available) ?? worlds[0];
  if (!world) throw new Error("The scene list is empty.");
  return {
    ...worldOf(world, catalog),
    surfaceMode: hasPatch ? "printed" : "gray_control",
    quality: "balanced",
    cameraMode: "orbit",
    turntable: false,
    physicalSideCm: 61,
  };
}

function rank(patch: GalleryPatch) {
  if (patch.id.includes("fpi_v6_")) return 0;
  if (patch.id.includes("fpi_apex_v5_master")) return 1;
  return patch.objective === "fpi" ? 2 : 3;
}

/** Posters that fake a person work best on a wall, so they come first here. */
export const wallFirst = (patches: readonly GalleryPatch[]) =>
  [...patches].sort((a, b) => rank(a) - rank(b));

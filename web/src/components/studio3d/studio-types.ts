import type {
  StudioCameraPose,
  StudioLightingId,
  StudioMountId,
  StudioQualityTier,
  StudioSurfaceMode,
  StudioWorldId,
} from "../../api/studio3d-schema";

export type StudioCameraMode = "orbit" | "freeroam";

export interface StudioSceneState {
  readonly worldId: StudioWorldId;
  readonly mountId: StudioMountId;
  readonly lightingId: StudioLightingId;
  readonly surfaceMode: StudioSurfaceMode;
  readonly quality: StudioQualityTier;
  readonly cameraMode: StudioCameraMode;
  readonly turntable: boolean;
  readonly physicalSideCm: number;
  readonly bowCm: number;
  readonly tiltDeg: number;
  readonly sunElevationDeg: number;
  readonly sunAzimuthDeg: number;
  readonly sunIntensity: number;
  readonly kelvin: number;
  readonly exposure: number;
  readonly patchImageUrl: string | null;
}

export interface StudioTelemetry {
  readonly distanceM: number;
  readonly azimuthDeg: number;
  readonly elevationDeg: number;
  readonly vfovDeg: number;
  readonly fps: number;
  readonly posterCoveragePct: number;
  readonly posterScreenBox: readonly [number, number, number, number] | null;
  readonly cameraPose: StudioCameraPose;
}

export interface StudioLoadState {
  readonly loading: boolean;
  readonly label: string;
  readonly progress: number | null;
  readonly error: string | null;
}

export interface StudioEngineHandle {
  applyState(state: StudioSceneState): void;
  setCameraPose(pose: StudioCameraPose, animate?: boolean): void;
  resetCamera(): void;
  captureFrameBlob(maxDim?: number, quality?: number): Promise<Blob>;
  getCameraPose(): StudioCameraPose;
  resize(width: number, height: number): void;
  dispose(): void;
}

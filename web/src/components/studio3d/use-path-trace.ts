import { useEffect, useRef, useState } from "react";
import { pathtraceStudio3D } from "../../api/client";
import type { StudioPathTraceRequest, StudioPathTraceResponse } from "../../api/studio3d-schema";
import { reportFailure } from "../ui/toaster";
import type { SceneSettings } from "./presets";
import type { StudioEngineHandle } from "./studio-types";

export const SAMPLES = [
  { value: "32", label: "32 samples" },
  { value: "64", label: "64 samples" },
  { value: "128", label: "128 samples" },
] as const;
export type Samples = (typeof SAMPLES)[number]["value"];

export interface Capture {
  readonly request: StudioPathTraceRequest;
  readonly preview: Blob;
  readonly result: StudioPathTraceResponse;
}

interface Shot {
  readonly engine: StudioEngineHandle;
  readonly container: HTMLElement;
  readonly scene: SceneSettings;
  readonly patchId: string | null;
  readonly models: readonly string[];
  readonly defense: boolean;
}

const clamp = (value: number, min: number, max: number) =>
  Math.max(min, Math.min(max, Math.round(value)));

function traceRequest({ engine, container, scene, patchId, models, defense }: Shot, spp: number) {
  const ratio = container.clientWidth / container.clientHeight;
  const width = clamp(1024 * ratio, 320, 1280);
  return {
    patch_id: patchId,
    world_id: scene.worldId,
    mount_id: scene.mountId,
    lighting_id: scene.lightingId,
    surface_mode: scene.surfaceMode,
    physical_side_cm: scene.physicalSideCm,
    bow_cm: scene.bowCm,
    tilt_deg: scene.tiltDeg,
    sun_elevation_deg: scene.sunElevationDeg,
    sun_azimuth_deg: scene.sunAzimuthDeg,
    sun_intensity: scene.sunIntensity,
    kelvin: scene.kelvin,
    exposure: scene.exposure,
    camera: structuredClone(engine.getCameraPose()),
    width,
    height: clamp(width / ratio, 240, 1024),
    spp,
    include_gray_control: scene.surfaceMode !== "gray_control",
    run_foureyes: defense,
    eval_models: [...models],
  } satisfies StudioPathTraceRequest;
}

export function usePathTrace() {
  const [capture, setCapture] = useState<Capture | null>(null);
  const [samples, setSamples] = useState<Samples>("32");
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const generation = useRef(0);
  const inFlight = useRef(false);

  useEffect(
    () => () => {
      ++generation.current;
    },
    [],
  );

  useEffect(() => {
    if (!busy) return;
    const start = performance.now();
    setSeconds(0);
    const timer = setInterval(
      () => setSeconds(Math.floor((performance.now() - start) / 1000)),
      250,
    );
    return () => clearInterval(timer);
  }, [busy]);

  const run = async (request: StudioPathTraceRequest, getPreview: () => Promise<Blob>) => {
    if (inFlight.current) return;
    const id = ++generation.current;
    inFlight.current = true;
    setBusy(true);
    try {
      const preview = await getPreview();
      if (id !== generation.current) return;
      const result = await pathtraceStudio3D(request);
      if (id === generation.current) setCapture({ request, preview, result });
    } catch (cause) {
      if (id === generation.current) reportFailure("Path trace failed", cause);
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };

  return {
    capture,
    samples,
    setSamples,
    busy,
    seconds,
    render: (shot: Shot) => {
      if (!shot.container.clientWidth || !shot.container.clientHeight) return;
      void run(traceRequest(shot, Number(samples)), () => shot.engine.captureFrameBlob(1280, 0.98));
    },
    again: () => {
      if (!capture) return;
      const { request, preview } = capture;
      void run({ ...request, spp: Number(samples) }, async () => preview);
    },
    close: () => {
      ++generation.current;
      setCapture(null);
    },
  };
}

export type PathTrace = ReturnType<typeof usePathTrace>;

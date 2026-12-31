import { type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { detectStudio3DFrame } from "../../api/client";
import type { StudioCameraPose, StudioDetectFrameResponse } from "../../api/studio3d-schema";
import { errorMessage } from "../../hooks/use-resource";
import { reportFailure } from "../ui/toaster";
import type { StudioEngineHandle } from "./studio-types";

const SCAN_MS = 500;
const MOVED_M = 0.001;

const moved = (a: StudioCameraPose, b: StudioCameraPose) =>
  a.vfov_deg !== b.vfov_deg ||
  a.position.some((value, axis) => Math.abs(value - (b.position[axis] ?? 0)) > MOVED_M) ||
  a.target.some((value, axis) => Math.abs(value - (b.target[axis] ?? 0)) > MOVED_M);

interface VisionInputs {
  readonly engine: StudioEngineHandle | null;
  readonly container: RefObject<HTMLElement | null>;
  readonly models: readonly string[];
  readonly paused: boolean;
}

/** Sends what the camera sees to the detectors, once or on a timer. */
export function useVision({ engine, container, models, paused }: VisionInputs) {
  const [live, setLive] = useState(false);
  const [defense, setDefense] = useState(true);
  const [frame, setFrame] = useState<StudioDetectFrameResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);
  const version = useRef(0);
  const snapPose = useRef<StudioCameraPose | null>(null);

  const invalidate = useCallback(() => {
    ++version.current;
    snapPose.current = null;
    setFrame(null);
  }, []);

  /** A single detection stops being true as soon as the camera moves. */
  const checkPose = useCallback(
    (pose: StudioCameraPose) => {
      if (snapPose.current && moved(snapPose.current, pose)) invalidate();
    },
    [invalidate],
  );

  const detect = useCallback(async () => {
    if (!engine || paused || inFlight.current || document.hidden) return;
    if (!container.current?.clientWidth) return;
    const id = version.current;
    inFlight.current = true;
    setBusy(true);
    try {
      snapPose.current = live ? null : engine.getCameraPose();
      const blob = await engine.captureFrameBlob(960, 0.94);
      if (id !== version.current) return;
      const next = await detectStudio3DFrame(blob, models, defense);
      if (id === version.current) setFrame(next);
    } catch (cause) {
      if (id !== version.current) return;
      setLive(false);
      reportFailure("Detection failed", errorMessage(cause));
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }, [engine, container, models, defense, paused, live]);

  useEffect(() => {
    invalidate();
    const scanning = live && !paused;
    if (scanning) void detect();
    const timer = scanning ? window.setInterval(() => void detect(), SCAN_MS) : undefined;
    return () => {
      window.clearInterval(timer);
      ++version.current;
    };
  }, [live, paused, detect, invalidate]);

  return {
    live,
    setLive,
    defense,
    setDefense,
    frame,
    busy,
    detect: () => void detect(),
    invalidate,
    checkPose,
  };
}

export type Vision = ReturnType<typeof useVision>;

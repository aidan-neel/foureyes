import { useCallback, useEffect, useRef, useState } from "react";
import {
  analyzeLiveFrame,
  analyzeRtspFrame,
  resetLiveTracker,
  startRtspStream,
  stopRtspStream,
} from "../../api/client";
import type { LiveFrameResponse } from "../../api/schema";
import { errorMessage } from "../../hooks/use-resource";
import {
  BACK_CAMERA,
  type CameraChoice,
  type CameraProblem,
  cameraProblem,
  hasCameraApi,
  INSECURE_PAGE,
  listCameras,
  openCamera,
  otherCamera,
} from "./camera";
import {
  newFrameClock,
  newSessionId,
  sleep,
  tickByMediaTime,
  watchVideoFrames,
} from "./frame-clock";
import {
  follow,
  type LivePatch,
  type Placement,
  type Target,
  type TrackedDetection,
  trackDetections,
} from "./geometry";
import { appendSample, type FrameParams, type ScoreSample } from "./options";
import { drawFrame, loadImage, type Picture } from "./picture";

export type Source = "none" | "camera" | "photo" | "stream";

interface SessionInput {
  readonly params: FrameParams;
  readonly patchScale: number;
}

const RETRY_MS = 250;
const GAP_SMOOTHING = 0.2;

export function useLiveSession({ params, patchScale }: SessionInput) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const choiceRef = useRef<CameraChoice>(BACK_CAMERA);
  // Every start and stop bumps the generation, so replies to an older source are dropped.
  const genRef = useRef(0);
  const sessionRef = useRef("");
  const lastResultAt = useRef<number | null>(null);
  const nextKey = useRef(0);
  const inputRef = useRef({ params, patchScale });
  const placementRef = useRef<Placement | null>(null);
  const patchImageRef = useRef<HTMLImageElement | null>(null);
  const photoRef = useRef<HTMLImageElement | null>(null);
  const rtspRef = useRef(false);
  const photoQueue = useRef({ busy: false, stale: false });

  const [source, setSource] = useState<Source>("none");
  const [starting, setStarting] = useState(false);
  const [flipping, setFlipping] = useState(false);
  const [problem, setProblem] = useState<CameraProblem | null>(null);
  const [picture, setPicture] = useState<Picture | null>(null);
  const [frame, setFrame] = useState<LiveFrameResponse | null>(null);
  const [detections, setDetections] = useState<readonly TrackedDetection[]>([]);
  const [defended, setDefended] = useState<readonly TrackedDetection[]>([]);
  const [history, setHistory] = useState<readonly ScoreSample[]>([]);
  const [frameGap, setFrameGap] = useState<number | null>(null);
  const [placement, setPlacement] = useState<Placement | null>(null);
  const [cameras, setCameras] = useState<readonly string[]>([]);
  const [failure, setFailure] = useState<string | null>(null);

  const place = useCallback((next: Placement | null) => {
    placementRef.current = next;
    setPlacement(next);
  }, []);

  const clearResults = useCallback(() => {
    lastResultAt.current = null;
    setFrame(null);
    setDetections([]);
    setDefended([]);
    setHistory([]);
    setFrameGap(null);
    setFailure(null);
  }, []);

  const applyResult = useCallback(
    (result: LiveFrameResponse, moving: boolean) => {
      const now = performance.now();
      const previous = lastResultAt.current;
      lastResultAt.current = now;
      setFrame(result);
      setFailure(null);
      setFrameGap((current) => {
        if (!moving || previous === null) return null;
        const gap = now - previous;
        return current === null ? gap : current + (gap - current) * GAP_SMOOTHING;
      });
      // The first frame includes loading the model, which would flatten the latency chart.
      const warmingUp = moving && previous === null;
      if (!warmingUp) setHistory((current) => appendSample(moving ? current : [], result));
      const newKey = () => {
        nextKey.current += 1;
        return `box-${nextKey.current}`;
      };
      setDetections((current) => trackDetections(current, result.before_detections, newKey));
      setDefended((current) => trackDetections(current, result.after_detections, newKey));
      const held = placementRef.current;
      if (moving && held) place(follow(held, result.before_detections, result.after_detections));
    },
    [place],
  );

  const drawable = useCallback(
    () => ({
      placement: patchImageRef.current ? placementRef.current : null,
      patchImage: patchImageRef.current,
      patchScale: inputRef.current.patchScale,
    }),
    [],
  );

  const stop = useCallback(() => {
    genRef.current += 1;
    for (const track of streamRef.current?.getTracks() ?? []) track.stop();
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    if (photoRef.current) URL.revokeObjectURL(photoRef.current.src);
    photoRef.current = null;
    if (sessionRef.current) void resetLiveTracker(sessionRef.current).catch(() => undefined);
    sessionRef.current = "";
    clearResults();
    place(null);
    if (rtspRef.current) void stopRtspStream().catch(() => undefined);
    rtspRef.current = false;
    setSource("none");
    setPicture(null);
    setStarting(false);
  }, [clearResults, place]);

  useEffect(() => stop, [stop]);

  const scoreScale = `${params.version}:${params.mode}`;
  // biome-ignore lint/correctness/useExhaustiveDependencies: scores of two models do not share a scale.
  useEffect(() => setHistory([]), [scoreScale]);

  const cameraPump = useCallback(
    async (gen: number, sessionId: string) => {
      const video = videoRef.current;
      if (!video) return;
      const clock = newFrameClock();
      const active = () => genRef.current === gen;
      const hasCallbacks = watchVideoFrames(video, () => clock, active);
      const canvas = document.createElement("canvas");
      let sent = -1;
      while (active()) {
        if (video.readyState < 2 || video.videoWidth === 0) {
          await sleep(40);
          continue;
        }
        if (!hasCallbacks) tickByMediaTime(video, clock);
        if (clock.seq === sent) {
          await sleep(8);
          continue;
        }
        const { seq: sourceSeq, captureMs } = clock;
        const blob = await drawFrame(canvas, video, drawable());
        if (!active()) break;
        if (!blob) continue;
        sent = sourceSeq;
        const { params } = inputRef.current;
        try {
          const result = await analyzeLiveFrame(blob, {
            ...params,
            sessionId,
            sourceSeq,
            captureMs,
          });
          if (!active()) break;
          if (params === inputRef.current.params) applyResult(result, true);
        } catch (cause) {
          if (!active()) break;
          setFailure(errorMessage(cause));
          await sleep(RETRY_MS);
        }
      }
    },
    [applyResult, drawable],
  );

  const streamPump = useCallback(
    async (gen: number, sessionId: string) => {
      while (genRef.current === gen) {
        const { params } = inputRef.current;
        try {
          const result = await analyzeRtspFrame({ ...params, sessionId });
          if (genRef.current !== gen) break;
          if (params === inputRef.current.params) applyResult(result, true);
        } catch (cause) {
          if (genRef.current !== gen) break;
          setFailure(errorMessage(cause));
          await sleep(RETRY_MS);
        }
      }
    },
    [applyResult],
  );

  const startCamera = useCallback(
    async (choice: CameraChoice = choiceRef.current) => {
      stop();
      setProblem(null);
      if (!hasCameraApi()) {
        setProblem(INSECURE_PAGE);
        return;
      }
      const gen = genRef.current;
      setStarting(true);
      try {
        const stream = await openCamera(choice);
        const video = videoRef.current;
        if (!video || genRef.current !== gen) {
          for (const track of stream.getTracks()) track.stop();
          return;
        }
        choiceRef.current = choice;
        streamRef.current = stream;
        stream.getVideoTracks()[0]?.addEventListener("ended", () => {
          if (genRef.current !== gen) return;
          stop();
          setProblem({ title: "Camera stopped", detail: "Start it again to continue." });
        });
        video.srcObject = stream;
        await video.play();
        if (genRef.current !== gen) return;
        sessionRef.current = newSessionId();
        setSource("camera");
        void cameraPump(gen, sessionRef.current);
        const found = await listCameras();
        if (genRef.current === gen) setCameras(found);
      } catch (cause) {
        if (genRef.current !== gen) return;
        stop();
        setProblem(cameraProblem(cause));
      } finally {
        if (genRef.current === gen) setStarting(false);
      }
    },
    [cameraPump, stop],
  );

  const flipCamera = useCallback(async () => {
    setFlipping(true);
    await startCamera(otherCamera(choiceRef.current, streamRef.current, cameras));
    setFlipping(false);
  }, [cameras, startCamera]);

  const analyzePhoto = useCallback(async () => {
    const queue = photoQueue.current;
    queue.stale = true;
    if (queue.busy) return;
    queue.busy = true;
    const canvas = document.createElement("canvas");
    while (queue.stale && photoRef.current) {
      queue.stale = false;
      const gen = genRef.current;
      const sessionId = sessionRef.current;
      try {
        const blob = await drawFrame(canvas, photoRef.current, drawable());
        if (!blob || genRef.current !== gen) continue;
        const { params } = inputRef.current;
        const result = await analyzeLiveFrame(blob, { ...params, temporal: false, sessionId });
        if (genRef.current === gen) applyResult(result, false);
      } catch (cause) {
        if (genRef.current === gen) setFailure(errorMessage(cause));
      }
    }
    queue.busy = false;
  }, [applyResult, drawable]);

  const openPhoto = useCallback(
    async (file: File) => {
      stop();
      setProblem(null);
      const gen = genRef.current;
      try {
        const next = await loadImage(URL.createObjectURL(file));
        if (genRef.current !== gen) {
          URL.revokeObjectURL(next.src);
          return;
        }
        photoRef.current = next;
        sessionRef.current = newSessionId();
        setPicture({ src: next.src, width: next.naturalWidth, height: next.naturalHeight });
        setSource("photo");
        void analyzePhoto();
      } catch {
        setProblem({ title: "Photo didn’t open", detail: "Use a JPEG or PNG." });
      }
    },
    [analyzePhoto, stop],
  );

  const openStream = useCallback(
    async (url: string) => {
      stop();
      setProblem(null);
      const gen = genRef.current;
      setStarting(true);
      try {
        rtspRef.current = true;
        await startRtspStream(url);
        if (genRef.current !== gen) return;
        sessionRef.current = newSessionId();
        setSource("stream");
        void streamPump(gen, sessionRef.current);
      } catch (cause) {
        if (genRef.current !== gen) return;
        setProblem({ title: "Stream didn’t open", detail: errorMessage(cause) });
      } finally {
        if (genRef.current === gen) setStarting(false);
      }
    },
    [stop, streamPump],
  );

  useEffect(() => {
    inputRef.current = { params, patchScale };
    if (photoRef.current) void analyzePhoto();
  }, [params, patchScale, analyzePhoto]);

  const placePatch = useCallback(
    async (patch: LivePatch, target: Target) => {
      try {
        const image = await loadImage(patch.src);
        patchImageRef.current = image;
        const { class_name, x1, y1, x2, y2 } = target;
        place({ patch, target: { class_name, x1, y1, x2, y2 } });
        if (photoRef.current) void analyzePhoto();
      } catch {
        setFailure(`${patch.name} didn’t load`);
      }
    },
    [analyzePhoto, place],
  );

  const removePatch = useCallback(() => {
    place(null);
    if (photoRef.current) void analyzePhoto();
  }, [analyzePhoto, place]);

  return {
    videoRef,
    source,
    starting,
    flipping,
    problem,
    picture,
    frame,
    detections,
    defended,
    history,
    frameGap,
    placement,
    failure,
    canFlip: cameras.length > 1 && (source === "camera" || flipping),
    startCamera,
    flipCamera,
    openPhoto,
    openStream,
    stop,
    placePatch,
    removePatch,
  };
}

export type LiveSession = ReturnType<typeof useLiveSession>;

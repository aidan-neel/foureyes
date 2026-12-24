import { Upload } from "@mynaui/icons-react";
import { Button, Pill } from "@neel-ui/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  analyzeLiveFrame,
  analyzeRtspFrame,
  getLiveDefenseStatus,
  type LiveFrameParams,
  resetLiveTracker,
  startRtspStream,
  stopRtspStream,
} from "../api/client";
import type {
  HeatmapStyle,
  LiveFill,
  LiveFrameResponse,
  LiveGate,
  LiveMode,
  LiveVersion,
} from "../api/schema";
import { errorMessage, useResource } from "../hooks/use-resource";
import {
  CheckpointDownloads,
  Choice,
  DILATION_OPTIONS,
  type DilationValue,
  FILL_OPTIONS,
  type FrameClock,
  GATE_OPTIONS,
  HEATMAP_STYLE_OPTIONS,
  LiveReadout,
  LiveStatus,
  MODE_OPTIONS,
  newFrameClock,
  newSessionId,
  PANEL,
  sleep,
  THRESHOLD_OPTIONS,
  type ThresholdValue,
  ToggleField,
  tickByMediaTime,
  watchVideoFrames,
} from "./live-defense-parts";
import { DefenseViewer } from "./split-compare";
import { appendSample, modelThresholds, type ThreatSample } from "./threat-sparkline";
import { XRayInspector } from "./xray-inspector";

export function WebcamDefensePanel() {
  const { state, reload } = useResource(getLiveDefenseStatus);
  const status = state.status === "ready" ? state.data : null;
  const [version, setVersion] = useState<LiveVersion | null>(null);
  const [mode, setMode] = useState<LiveMode>("cascade");
  const [gate, setGate] = useState<LiveGate>("recall");
  const [fill, setFill] = useState<LiveFill>("gray");
  const [heatmapStyle, setHeatmapStyle] = useState<HeatmapStyle>("ember");
  const [xray, setXray] = useState(false);
  const [dilation, setDilation] = useState<DilationValue>("12");
  const [threshold, setThreshold] = useState<ThresholdValue>("0.15");
  const [runYolo, setRunYolo] = useState(true);
  const [temporal, setTemporal] = useState(true);
  const [rtspUrl, setRtspUrl] = useState("");
  const [photo, setPhoto] = useState<File | null>(null);
  const sessionIdRef = useRef<string>("");
  if (!sessionIdRef.current) sessionIdRef.current = newSessionId();
  const availableVersions = status?.available_versions ?? [];
  const chosen = availableVersions.find((item) => item.id === version)?.id;
  const selectedVersion: LiveVersion | undefined =
    chosen ?? status?.default_version ?? availableVersions[0]?.id;
  const versionInfo =
    availableVersions.find((item) => item.id === selectedVersion) ?? availableVersions[0] ?? null;
  const versionOptions = availableVersions.map((item) => ({ value: item.id, label: item.id }));
  const modeOptions = useMemo(
    () =>
      versionInfo?.has_haiku ? MODE_OPTIONS : MODE_OPTIONS.filter((item) => item.value !== "haiku"),
    [versionInfo?.has_haiku],
  );
  const effectiveMode: LiveMode = mode === "haiku" && !versionInfo?.has_haiku ? "fast" : mode;
  const thresholds = modelThresholds(effectiveMode, versionInfo, status);
  const options = useMemo(
    () => ({
      ...(selectedVersion ? { version: selectedVersion } : {}),
      mode: effectiveMode,
      gate,
      fill,
      heatmapStyle,
      xray,
      dilationPx: Number(dilation),
      pixelThreshold: Number(threshold),
      runYolo,
    }),
    [selectedVersion, effectiveMode, gate, fill, heatmapStyle, xray, dilation, threshold, runYolo],
  );
  const optionsRef = useRef({ ...options, temporal });
  const resetTracker = useCallback(
    (sessionId: string = sessionIdRef.current) =>
      resetLiveTracker(sessionId).then(
        () => undefined,
        () => undefined,
      ),
    [],
  );
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  // Every start/stop bumps the generation; loops and in-flight responses from an older
  // generation are discarded so a stale frame never repaints or feeds the new stream.
  const loopGenRef = useRef(0);
  const frameClockRef = useRef<FrameClock>(newFrameClock());
  const fileRef = useRef<HTMLInputElement>(null);
  const lastTimeRef = useRef<number | null>(null);
  const [live, setLive] = useState(false);
  const [rtspActive, setRtspActive] = useState(false);
  const [rtspConnecting, setRtspConnecting] = useState(false);
  const [testing, setTesting] = useState(false);
  const [history, setHistory] = useState<ThreatSample[]>([]);
  const [frame, setFrame] = useState<LiveFrameResponse | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    optionsRef.current = { ...options, temporal };
  }, [options, temporal]);

  const nextGeneration = useCallback(() => {
    loopGenRef.current += 1;
    return loopGenRef.current;
  }, []);

  const clearResults = useCallback(() => {
    setHistory([]);
    setFrame(null);
    setFps(null);
    lastTimeRef.current = null;
  }, []);

  const beginSession = useCallback(async () => {
    const previous = sessionIdRef.current;
    sessionIdRef.current = newSessionId();
    frameClockRef.current = newFrameClock();
    clearResults();
    await resetTracker(previous);
    return sessionIdRef.current;
  }, [clearResults, resetTracker]);

  const stopWebcam = useCallback(() => {
    nextGeneration();
    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) for (const track of stream.getTracks()) track.stop();
    const video = videoRef.current;
    if (video) video.srcObject = null;
    lastTimeRef.current = null;
    void resetTracker();
    setLive(false);
    setFps(null);
  }, [nextGeneration, resetTracker]);

  const stopRtsp = useCallback(() => {
    nextGeneration();
    lastTimeRef.current = null;
    void resetTracker();
    setRtspActive(false);
    setFps(null);
    void stopRtspStream().catch(() => undefined);
  }, [nextGeneration, resetTracker]);

  useEffect(
    () => () => {
      stopWebcam();
      stopRtsp();
    },
    [stopWebcam, stopRtsp],
  );

  const applyResult = useCallback((result: LiveFrameResponse, now: number) => {
    const previous = lastTimeRef.current;
    lastTimeRef.current = now;
    setFrame(result);
    setHistory((previous) => appendSample(previous, result));
    setError(null);
    if (previous === null) setFps(result.latency_ms > 0 ? 1000 / result.latency_ms : null);
    else setFps(1000 / Math.max(now - previous, 1));
  }, []);

  const pump = useCallback(
    async (gen: number, sessionId: string, frameCallbacks: boolean) => {
      let lastSentSeq = -1;
      while (loopGenRef.current === gen) {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.readyState < 2 || video.videoWidth === 0) {
          await sleep(40);
          continue;
        }
        const clock = frameClockRef.current;
        if (!frameCallbacks) tickByMediaTime(video, clock);
        if (clock.seq === lastSentSeq) {
          await sleep(8);
          continue;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const context = canvas.getContext("2d");
        if (!context) {
          nextGeneration();
          setError("Canvas 2D is unavailable in this browser.");
          break;
        }

        const sourceSeq = clock.seq;
        const captureMs = clock.captureMs;
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise<Blob | null>((resolve) =>
          canvas.toBlob(resolve, "image/jpeg", 0.8),
        );
        if (loopGenRef.current !== gen) break;
        if (!blob) continue;
        lastSentSeq = sourceSeq;

        try {
          const options = optionsRef.current;
          const params = { ...options, sessionId, sourceSeq, captureMs };
          const result = await analyzeLiveFrame(blob, params);
          if (loopGenRef.current !== gen) break;
          if (options === optionsRef.current) applyResult(result, performance.now());
        } catch (cause) {
          if (loopGenRef.current !== gen) break;
          setError(errorMessage(cause));
          await sleep(250);
        }
      }
    },
    [applyResult, nextGeneration],
  );

  const rtspPump = useCallback(
    async (gen: number, sessionId: string) => {
      while (loopGenRef.current === gen) {
        try {
          const options = optionsRef.current;
          const result = await analyzeRtspFrame({ ...options, sessionId });
          if (loopGenRef.current !== gen) break;
          if (options === optionsRef.current) applyResult(result, performance.now());
        } catch (cause) {
          if (loopGenRef.current !== gen) break;
          setError(errorMessage(cause));
          await sleep(250);
        }
      }
    },
    [applyResult],
  );

  const startWebcam = async () => {
    setError(null);
    stopRtsp();
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("No webcam API here. Open Forge at http://127.0.0.1:8097.");
      return;
    }

    setPhoto(null);
    const gen = nextGeneration();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      const video = videoRef.current;
      if (!video || loopGenRef.current !== gen) {
        for (const track of stream.getTracks()) track.stop();
        return;
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();
      if (loopGenRef.current !== gen) return;
      const sessionId = await beginSession();
      if (loopGenRef.current !== gen) return;
      setLive(true);
      const frameCallbacks = watchVideoFrames(
        video,
        () => frameClockRef.current,
        () => loopGenRef.current === gen,
      );
      void pump(gen, sessionId, frameCallbacks);
    } catch (cause) {
      if (loopGenRef.current !== gen) return;
      setError(`Webcam unavailable: ${errorMessage(cause)}. Use "Test Uploaded Photo" instead.`);
    }
  };

  const startRtsp = async () => {
    const url = rtspUrl.trim();
    if (!url) {
      setError("Enter an rtsp:// or rtsps:// stream URL.");
      return;
    }
    stopWebcam();
    setPhoto(null);
    const gen = nextGeneration();
    setError(null);
    setRtspConnecting(true);
    try {
      await startRtspStream(url);
      if (loopGenRef.current !== gen) return;
      const sessionId = await beginSession();
      if (loopGenRef.current !== gen) return;
      setRtspActive(true);
      void rtspPump(gen, sessionId);
    } catch (cause) {
      if (loopGenRef.current === gen) setError(`RTSP stream unavailable: ${errorMessage(cause)}`);
    } finally {
      setRtspConnecting(false);
    }
  };

  const upload = (file: File) => {
    if (file.type !== "image/jpeg" && file.type !== "image/png") {
      setError(`${file.name} is not a JPEG or PNG. Export it and retry.`);
      return;
    }
    stopWebcam();
    stopRtsp();
    clearResults();
    setPhoto(file);
  };

  useEffect(() => {
    if (!photo) {
      setTesting(false);
      return;
    }
    let current = true;
    setError(null);
    setTesting(true);
    const params: LiveFrameParams = {
      ...options,
      temporal: false,
      sessionId: sessionIdRef.current,
    };
    void analyzeLiveFrame(photo, params).then(
      (result) => {
        if (!current) return;
        setFrame(result);
        setHistory(appendSample([], result));
        setTesting(false);
      },
      (cause) => {
        if (!current) return;
        setError(errorMessage(cause));
        setTesting(false);
      },
    );
    return () => {
      current = false;
    };
  }, [photo, options]);

  return (
    <div className="flex flex-col gap-5">
      <LiveStatus
        state={state}
        reload={reload}
        selectedVersion={selectedVersion}
        thresholds={thresholds}
        error={error}
        onDismiss={() => setError(null)}
      />
      <section aria-label="Defense controls" className={`flex flex-col gap-4 ${PANEL}`}>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {versionOptions.length > 0 && selectedVersion ? (
            <Choice
              label="Defense version"
              options={versionOptions}
              value={selectedVersion}
              onChange={(next) => {
                clearResults();
                setVersion(next);
                void resetTracker();
              }}
            />
          ) : null}
          <Choice
            label="Model speed"
            options={modeOptions}
            value={effectiveMode}
            onChange={(next) => {
              clearResults();
              setMode(next);
            }}
          />
          <Choice label="Detection gate" options={GATE_OPTIONS} value={gate} onChange={setGate} />
          <Choice label="Mitigation fill" options={FILL_OPTIONS} value={fill} onChange={setFill} />
          <Choice
            label="Heatmap style"
            options={HEATMAP_STYLE_OPTIONS}
            value={heatmapStyle}
            onChange={setHeatmapStyle}
          />
          <Choice
            label="Mask dilation"
            options={DILATION_OPTIONS}
            value={dilation}
            onChange={setDilation}
          />
        </div>
        <div className="flex flex-wrap items-end gap-x-8 gap-y-3 border-[var(--color-line)] border-t pt-3.5">
          <div className="w-full sm:w-60">
            <Choice
              label="Mask probability threshold"
              options={THRESHOLD_OPTIONS}
              value={threshold}
              onChange={setThreshold}
            />
          </div>
          <ToggleField label="YOLO11n overlay" checked={runYolo} onChange={setRunYolo} />
          <ToggleField label="Motion tracking" checked={temporal} onChange={setTemporal} />
          <ToggleField label="Evidence X-Ray" checked={xray} onChange={setXray} />
        </div>
      </section>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant={live ? "destructive" : "primary"}
          onClick={() => (live ? stopWebcam() : void startWebcam())}
        >
          {live ? "Stop Webcam" : "Start Webcam"}
        </Button>
        <input
          ref={fileRef}
          type="file"
          accept="image/png,image/jpeg"
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) upload(file);
          }}
        />
        <Button
          variant="secondary"
          status={testing ? "pending" : "idle"}
          pendingLabel="Analyzing…"
          onClick={() => fileRef.current?.click()}
        >
          <Upload />
          Test Uploaded Photo
        </Button>
        {live ? (
          <Pill size="sm" tone="success" dot>
            Webcam live
          </Pill>
        ) : null}
        <video ref={videoRef} autoPlay playsInline muted className="hidden" />
        <canvas ref={canvasRef} className="hidden" />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={rtspUrl}
          onChange={(event) => setRtspUrl(event.target.value)}
          placeholder="rtsp://user:pass@host/stream"
          aria-label="RTSP stream URL"
          className="min-w-[220px] flex-1 rounded-md bg-surface px-2.5 py-1.5 text-fg text-label shadow-[inset_0_0_0_1px_var(--color-line)] outline-none focus-visible:ring-2 focus-visible:ring-primary"
        />
        <Button
          variant={rtspActive ? "destructive" : "secondary"}
          status={rtspConnecting ? "pending" : "idle"}
          pendingLabel="Connecting…"
          onClick={() => (rtspActive ? stopRtsp() : void startRtsp())}
        >
          {rtspActive ? "Stop RTSP" : "Start RTSP"}
        </Button>
        {rtspActive ? (
          <Pill size="sm" tone="success" dot>
            RTSP live
          </Pill>
        ) : null}
      </div>
      <LiveReadout
        frame={frame}
        fps={fps}
        temporal={temporal}
        history={history}
        thresholds={thresholds}
      />
      <DefenseViewer frame={frame} />
      <XRayInspector
        xray={frame?.xray ?? null}
        enabled={xray}
        version={frame?.version ?? selectedVersion}
      />
      {status && status.downloads.length > 0 ? (
        <CheckpointDownloads downloads={status.downloads} />
      ) : null}
    </div>
  );
}

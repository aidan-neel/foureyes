import { Upload } from "@mynaui/icons-react";
import { Button, Pill, Spinner, StatusNotice } from "@neel-ui/react";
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
  FILL_LABELS,
  FILL_OPTIONS,
  type FrameClock,
  formatScore,
  GATE_OPTIONS,
  HEATMAP_STYLE_LABELS,
  HEATMAP_STYLE_OPTIONS,
  LiveReadout,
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
import { ZoomImage } from "./media";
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
  const lastFileRef = useRef<File | null>(null);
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
  const options: LiveFrameParams = useMemo(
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
      temporal,
      sessionId: sessionIdRef.current,
    }),
    [
      selectedVersion,
      effectiveMode,
      gate,
      fill,
      heatmapStyle,
      xray,
      dilation,
      threshold,
      runYolo,
      temporal,
    ],
  );
  const optionsRef = useRef(options);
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
  const [frame, setFrame] = useState<LiveFrameResponse | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    optionsRef.current = options;
  }, [options]);

  const nextGeneration = useCallback(() => {
    loopGenRef.current += 1;
    return loopGenRef.current;
  }, []);

  const beginSession = useCallback(async () => {
    const previous = sessionIdRef.current;
    sessionIdRef.current = newSessionId();
    frameClockRef.current = newFrameClock();
    lastTimeRef.current = null;
    await resetTracker(previous);
    return sessionIdRef.current;
  }, [resetTracker]);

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
          const params = { ...optionsRef.current, sessionId, sourceSeq, captureMs };
          const result = await analyzeLiveFrame(blob, params);
          if (loopGenRef.current !== gen) break;
          applyResult(result, performance.now());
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
          const result = await analyzeRtspFrame({ ...optionsRef.current, sessionId });
          if (loopGenRef.current !== gen) break;
          applyResult(result, performance.now());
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
    const gen = nextGeneration();
    setError(null);
    setRtspConnecting(true);
    try {
      await startRtspStream(url);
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

  const analyzeFile = useCallback(
    async (file: File, override?: Partial<LiveFrameParams>) => {
      if (file.type !== "image/jpeg" && file.type !== "image/png") {
        setError(`${file.name} is not a JPEG or PNG. Export it and retry.`);
        return;
      }

      lastFileRef.current = file;
      stopWebcam();
      stopRtsp();
      const gen = loopGenRef.current;
      setError(null);
      setTesting(true);
      try {
        const result = await analyzeLiveFrame(file, {
          ...optionsRef.current,
          ...override,
          temporal: false,
        });
        if (loopGenRef.current !== gen) return;
        setFrame(result);
        setFps(null);
      } catch (cause) {
        if (loopGenRef.current === gen) setError(errorMessage(cause));
      } finally {
        setTesting(false);
      }
    },
    [stopRtsp, stopWebcam],
  );

  const reanalyzeLastFile = useCallback(
    (override: Partial<LiveFrameParams>) => {
      if (!live && !rtspActive && lastFileRef.current) {
        void analyzeFile(lastFileRef.current, override);
      }
    },
    [analyzeFile, live, rtspActive],
  );

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold text-title">Live Webcam Defense</h2>
        {status ? (
          <>
            <Pill size="sm" tone={status.ready ? "success" : "warning"} dot>
              {status.ready ? `Frozen ${selectedVersion ?? ""} ready` : "Not ready"}
            </Pill>
            <Pill size="sm" face="code" title={status.git_head ?? undefined}>
              {status.device} · {status.models_loaded ? "loaded" : "lazy"} · thr@5{" "}
              {formatScore(versionInfo?.thr_at_5 ?? status.thr_at_5)} · thr@1{" "}
              {formatScore(versionInfo?.thr_at_1 ?? status.thr_at_1)}
            </Pill>
          </>
        ) : null}
      </div>
      {state.status === "loading" ? <Spinner size="md" label="Loading live defense" /> : null}
      {state.status === "error" ? (
        <StatusNotice
          tone="danger"
          title="Live defense status did not load"
          description={state.message}
          action={<Button onClick={() => void reload()}>Retry</Button>}
        />
      ) : null}
      {status && !status.ready ? (
        <StatusNotice
          tone="warning"
          title="Defense is not ready"
          description={status.error ?? "Frozen operating points are missing."}
        />
      ) : null}
      {error ? (
        <StatusNotice
          tone="danger"
          title="Live analysis failed"
          description={error}
          onDismiss={() => setError(null)}
        />
      ) : null}
      <section aria-label="Defense controls" className={`flex flex-col gap-4 ${PANEL}`}>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {versionOptions.length > 0 && selectedVersion ? (
            <Choice
              label="Defense version"
              options={versionOptions}
              value={selectedVersion}
              onChange={(next) => {
                setVersion(next);
                void resetTracker();
              }}
            />
          ) : null}
          <Choice
            label="Model speed"
            options={modeOptions}
            value={effectiveMode}
            onChange={setMode}
          />
          <Choice label="Detection gate" options={GATE_OPTIONS} value={gate} onChange={setGate} />
          <Choice label="Mitigation fill" options={FILL_OPTIONS} value={fill} onChange={setFill} />
          <Choice
            label="Heatmap style"
            options={HEATMAP_STYLE_OPTIONS}
            value={heatmapStyle}
            onChange={(next) => {
              setHeatmapStyle(next);
              reanalyzeLastFile({ heatmapStyle: next });
            }}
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
          <ToggleField
            label="Evidence X-Ray"
            checked={xray}
            onChange={(next) => {
              setXray(next);
              reanalyzeLastFile({ xray: next });
            }}
          />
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
            if (file) void analyzeFile(file);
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
      <LiveReadout frame={frame} fps={fps} temporal={temporal} />
      <div className="grid gap-4 md:grid-cols-3">
        <ZoomImage
          src={frame?.before_jpeg_b64 ?? null}
          title="Input + YOLO before"
          aspect="aspect-[4/3]"
        />
        <ZoomImage
          src={frame?.heatmap_jpeg_b64 ?? null}
          title={`Defense ${frame?.version ?? selectedVersion ?? ""} · ${HEATMAP_STYLE_LABELS[frame?.heatmap_style ?? heatmapStyle]}`}
          aspect="aspect-[4/3]"
        />
        <ZoomImage
          src={frame?.after_jpeg_b64 ?? null}
          title={`Mitigated (${FILL_LABELS[fill]}) + YOLO after`}
          aspect="aspect-[4/3]"
        />
      </div>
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

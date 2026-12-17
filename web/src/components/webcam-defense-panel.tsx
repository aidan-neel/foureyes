import { Download, Upload } from "@mynaui/icons-react";
import { Button, Pill, Spinner, StatusNotice, Switch } from "@neel-ui/react";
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
import type { LiveFill, LiveFrameResponse, LiveGate, LiveMode, LiveVersion } from "../api/schema";
import { errorMessage, useResource } from "../hooks/use-resource";
import {
  Choice,
  DILATION_OPTIONS,
  type DilationValue,
  FILL_LABELS,
  FILL_OPTIONS,
  formatBytes,
  formatScore,
  GATE_OPTIONS,
  MODE_OPTIONS,
  newSessionId,
  PANEL,
  THRESHOLD_OPTIONS,
  type ThresholdValue,
  TRACK_STATE_LABELS,
  trackStateTone,
} from "./live-defense-parts";
import { Stat, ZoomImage } from "./media";

export function WebcamDefensePanel() {
  const { state, reload } = useResource(getLiveDefenseStatus);
  const status = state.status === "ready" ? state.data : null;
  const [version, setVersion] = useState<LiveVersion>("v6");
  const [mode, setMode] = useState<LiveMode>("cascade");
  const [gate, setGate] = useState<LiveGate>("recall");
  const [fill, setFill] = useState<LiveFill>("gray");
  const [dilation, setDilation] = useState<DilationValue>("12");
  const [threshold, setThreshold] = useState<ThresholdValue>("0.15");
  const [runYolo, setRunYolo] = useState(true);
  const [temporal, setTemporal] = useState(true);
  const [rtspUrl, setRtspUrl] = useState("");
  const sessionIdRef = useRef<string>("");
  if (!sessionIdRef.current) sessionIdRef.current = newSessionId();
  const availableVersions = status?.available_versions ?? [];
  const versionReady = availableVersions.some((item) => item.id === version);
  const selectedVersion = versionReady ? version : (status?.default_version ?? version);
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
      version: selectedVersion,
      mode: effectiveMode,
      gate,
      fill,
      dilationPx: Number(dilation),
      pixelThreshold: Number(threshold),
      runYolo,
      temporal,
      sessionId: sessionIdRef.current,
    }),
    [selectedVersion, effectiveMode, gate, fill, dilation, threshold, runYolo, temporal],
  );
  const optionsRef = useRef(options);
  const resetTracker = useCallback(() => {
    void resetLiveTracker(sessionIdRef.current).catch(() => undefined);
  }, []);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const loopRef = useRef(false);
  const rtspLoopRef = useRef(false);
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

  useEffect(() => {
    if (!status) return;
    const ids = status.available_versions.map((item) => item.id);
    if (ids.length > 0 && !ids.includes(version)) {
      const fallback = status.default_version ?? ids[0];
      if (fallback) setVersion(fallback);
    }
  }, [status, version]);

  const stopWebcam = useCallback(() => {
    loopRef.current = false;
    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) for (const track of stream.getTracks()) track.stop();
    const video = videoRef.current;
    if (video) video.srcObject = null;
    lastTimeRef.current = null;
    resetTracker();
    setLive(false);
    setFps(null);
  }, [resetTracker]);

  const stopRtsp = useCallback(() => {
    rtspLoopRef.current = false;
    lastTimeRef.current = null;
    resetTracker();
    setRtspActive(false);
    setFps(null);
    void stopRtspStream().catch(() => undefined);
  }, [resetTracker]);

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

  const pump = useCallback(async () => {
    while (loopRef.current) {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2 || video.videoWidth === 0) {
        await new Promise((resolve) => window.setTimeout(resolve, 40));
        continue;
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) {
        loopRef.current = false;
        setError("Canvas 2D is unavailable in this browser.");
        break;
      }

      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.8),
      );
      if (!loopRef.current) break;
      if (!blob) continue;

      try {
        const result = await analyzeLiveFrame(blob, optionsRef.current);
        if (!loopRef.current) break;
        applyResult(result, performance.now());
      } catch (cause) {
        if (!loopRef.current) break;
        setError(errorMessage(cause));
        await new Promise((resolve) => window.setTimeout(resolve, 250));
      }
    }
  }, [applyResult]);

  const rtspPump = useCallback(async () => {
    while (rtspLoopRef.current) {
      try {
        const result = await analyzeRtspFrame(optionsRef.current);
        if (!rtspLoopRef.current) break;
        applyResult(result, performance.now());
      } catch (cause) {
        if (!rtspLoopRef.current) break;
        setError(errorMessage(cause));
        await new Promise((resolve) => window.setTimeout(resolve, 250));
      }
    }
  }, [applyResult]);

  const startWebcam = async () => {
    setError(null);
    stopRtsp();
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("No webcam API here. Open Forge at http://127.0.0.1:8097.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) {
        for (const track of stream.getTracks()) track.stop();
        return;
      }

      video.srcObject = stream;
      await video.play();
      lastTimeRef.current = null;
      resetTracker();
      loopRef.current = true;
      setLive(true);
      void pump();
    } catch (cause) {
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
    rtspLoopRef.current = false;
    setError(null);
    setRtspConnecting(true);
    try {
      await startRtspStream(url);
      lastTimeRef.current = null;
      resetTracker();
      rtspLoopRef.current = true;
      setRtspActive(true);
      void rtspPump();
    } catch (cause) {
      setError(`RTSP stream unavailable: ${errorMessage(cause)}`);
    } finally {
      setRtspConnecting(false);
    }
  };

  const analyzeFile = async (file: File) => {
    if (file.type !== "image/jpeg" && file.type !== "image/png") {
      setError(`${file.name} is not a JPEG or PNG. Export it and retry.`);
      return;
    }

    stopWebcam();
    stopRtsp();
    setError(null);
    setTesting(true);
    try {
      setFrame(await analyzeLiveFrame(file, { ...optionsRef.current, temporal: false }));
      setFps(null);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setTesting(false);
    }
  };

  const yoloCount = `${frame?.before_detections.length ?? 0} → ${frame?.after_detections.length ?? 0}`;
  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold text-title">Live Webcam Defense</h2>
        {status ? (
          <>
            <Pill size="sm" tone={status.ready ? "success" : "warning"} dot>
              {status.ready ? `Frozen ${selectedVersion} ready` : "Not ready"}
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
      <section
        aria-label="Defense controls"
        className={`grid gap-4 sm:grid-cols-2 lg:grid-cols-3 ${PANEL}`}
      >
        {versionOptions.length > 0 ? (
          <Choice
            label="Defense version"
            options={versionOptions}
            value={selectedVersion}
            onChange={(next) => {
              setVersion(next);
              resetTracker();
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
          label="Mask dilation"
          options={DILATION_OPTIONS}
          value={dilation}
          onChange={setDilation}
        />
        <Choice
          label="Mask probability threshold"
          options={THRESHOLD_OPTIONS}
          value={threshold}
          onChange={setThreshold}
        />
        <div className="flex min-w-0 flex-col gap-1">
          <span className="text-fg-muted text-meta">YOLO11n overlay (before / after)</span>
          <Switch
            size="sm"
            label={runYolo ? "On" : "Off"}
            checked={runYolo}
            onCheckedChange={(checked) => setRunYolo(checked)}
          />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <span className="text-fg-muted text-meta">Motion tracking (temporal)</span>
          <Switch
            size="sm"
            label={temporal ? "On" : "Off"}
            checked={temporal}
            onCheckedChange={(checked) => setTemporal(checked)}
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
      <section aria-label="Live readout" className={`flex flex-col gap-3 ${PANEL}`}>
        <div className="flex flex-wrap items-center gap-2">
          <Pill tone={frame ? (frame.flagged ? "danger" : "success") : "neutral"} dot>
            {frame ? (frame.flagged ? "PATCH DETECTED" : "CLEAN") : "READY"}
          </Pill>
          {frame && temporal && frame.track_state && frame.track_state !== "clean" ? (
            <Pill size="sm" tone={trackStateTone(frame.track_state)} dot>
              {TRACK_STATE_LABELS[frame.track_state]}
            </Pill>
          ) : null}
          <span className="text-fg-muted text-meta">
            {frame
              ? `${frame.mode === "cascade" ? "Fable" : frame.mode === "haiku" ? "Haiku" : "Sonnet"} · ${FILL_LABELS[frame.fill]} · dilation ${frame.dilation_px} px · pixel ${frame.pixel_threshold.toFixed(2)}`
              : "Start the webcam, start an RTSP stream, or upload a photo to see live patch detection."}
          </span>
        </div>
        {frame ? (
          <dl className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-3 lg:grid-cols-6">
            <Stat label="Score" value={formatScore(frame.score)} />
            <Stat
              label={`Threshold (${frame.gate === "recall" ? "@5%" : "@1%"})`}
              value={formatScore(frame.threshold)}
            />
            <Stat label="Latency" value={`${frame.latency_ms.toFixed(0)} ms`} />
            <Stat label="FPS" value={fps === null ? "–" : fps.toFixed(1)} />
            <Stat
              label="Masked px"
              value={`${frame.mask_pixels} (${(frame.mask_frac * 100).toFixed(1)}%)`}
            />
            <Stat label="YOLO objects" value={yoloCount} />
          </dl>
        ) : null}
      </section>
      <div className="grid gap-4 md:grid-cols-3">
        <ZoomImage
          src={frame?.before_jpeg_b64 ?? null}
          title="Input + YOLO before"
          aspect="aspect-[4/3]"
        />
        <ZoomImage
          src={frame?.heatmap_jpeg_b64 ?? null}
          title={`Defense ${frame?.version ?? version} heatmap`}
          aspect="aspect-[4/3]"
        />
        <ZoomImage
          src={frame?.after_jpeg_b64 ?? null}
          title={`Mitigated (${FILL_LABELS[fill]}) + YOLO after`}
          aspect="aspect-[4/3]"
        />
      </div>
      {status && status.downloads.length > 0 ? (
        <section aria-label="Download checkpoints" className={`flex flex-col gap-2 ${PANEL}`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-fg text-sm">Download Checkpoints</span>
            <span className="text-fg-muted text-meta">
              Direct download for local M5 Pro / Localizer porting
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {status.downloads.map((item) => (
              <a
                key={item.id}
                href={item.url}
                download={item.filename}
                className="inline-flex items-center gap-1.5 rounded-md bg-surface px-2.5 py-1.5 font-medium text-fg text-xs shadow-[inset_0_0_0_1px_var(--color-line)] transition-colors hover:bg-hover"
              >
                <Download className="h-3.5 w-3.5 text-fg-muted" />
                <span>{item.label}</span>
                <span className="text-fg-muted">({formatBytes(item.size_bytes)})</span>
              </a>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}

import { Download } from "@mynaui/icons-react";
import { Button, Pill, SegmentedControl, Spinner, StatusNotice, Switch } from "@neel-ui/react";
import {
  LIVE_FILLS as FILL_VALUES,
  HEATMAP_STYLES as HEATMAP_STYLE_VALUES,
  type HeatmapStyle,
  type LiveDefenseStatus,
  type LiveDownloadFile,
  type LiveFrameResponse,
  type TrackState,
} from "../api/schema";
import type { Resource } from "../hooks/use-resource";
import { DetectionDiffBar } from "./detection-diff-bar";
import { Stat } from "./media";
import { type ThreatSample, ThreatSparkline, type Thresholds } from "./threat-sparkline";

export const TRACK_STATE_LABELS = {
  confirmed: "Confirmed",
  coasting: "Coasting (motion)",
  tentative: "Tentative",
} as const;

export function trackStateTone(state: TrackState): "success" | "accent" | "warning" {
  if (state === "confirmed") return "success";
  if (state === "coasting") return "accent";
  return "warning";
}

export function newSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `tab-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export const MODE_LABELS = {
  cascade: "Fable",
  fast: "Opus (142 FPS)",
  haiku: "Haiku (570 FPS)",
} as const;
const MODE_VALUES = ["cascade", "fast", "haiku"] as const;
export const MODE_OPTIONS = MODE_VALUES.map((value) => ({
  value,
  label: MODE_LABELS[value],
}));

export const GATE_LABELS = { recall: "High Recall (@5%)", strict: "Strict (@1%)" } as const;
const GATE_VALUES = ["recall", "strict"] as const;
export const GATE_OPTIONS = GATE_VALUES.map((value) => ({
  value,
  label: GATE_LABELS[value],
}));

export const FILL_LABELS = {
  gray: "Gray-Out",
  svd80: "0.8 SVD",
  bleed: "Seamless",
  blur: "Blur",
  telea: "Telea",
} as const;
export const FILL_OPTIONS = FILL_VALUES.map((value) => ({
  value,
  label: FILL_LABELS[value],
}));

export const HEATMAP_STYLE_LABELS: Record<HeatmapStyle, string> = {
  ember: "Ember",
  spectral: "Spectral",
  contour: "Contour",
  phosphor: "Phosphor",
};
export const HEATMAP_STYLE_OPTIONS = HEATMAP_STYLE_VALUES.map((value) => ({
  value,
  label: HEATMAP_STYLE_LABELS[value],
}));

export const DILATION_VALUES = ["0", "4", "12", "20"] as const;
export const DILATION_OPTIONS = DILATION_VALUES.map((value) => ({
  value,
  label: `${value} px`,
}));

export const THRESHOLD_VALUES = ["0.10", "0.15", "0.20", "0.30"] as const;
export const THRESHOLD_OPTIONS = THRESHOLD_VALUES.map((value) => ({ value, label: value }));

export type DilationValue = (typeof DILATION_VALUES)[number];
export type ThresholdValue = (typeof THRESHOLD_VALUES)[number];

export const PANEL = "rounded-card bg-chrome p-3 shadow-[inset_0_0_0_1px_var(--color-line)]";

export const formatScore = (value: number | null) => (value === null ? "–" : value.toFixed(3));

export const formatBytes = (bytes: number) => {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
};

export interface ChoiceProps<Value extends string> {
  readonly label: string;
  readonly options: readonly { readonly value: Value; readonly label: string }[];
  readonly value: Value;
  readonly onChange: (value: Value) => void;
}

export function Choice<Value extends string>({
  label,
  options,
  value,
  onChange,
}: ChoiceProps<Value>) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-fg-muted text-meta">{label}</span>
      <SegmentedControl
        size="sm"
        aria-label={label}
        className="**:data-[slot=item]:flex-auto **:data-[slot=item]:px-1"
        fullWidth
        options={options}
        value={value}
        onValueChange={onChange}
      />
    </div>
  );
}

export function ToggleField({
  label,
  checked,
  onChange,
}: {
  readonly label: string;
  readonly checked: boolean;
  readonly onChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-fg-muted text-meta">{label}</span>
      <Switch
        size="sm"
        label={checked ? "On" : "Off"}
        checked={checked}
        onCheckedChange={onChange}
      />
    </div>
  );
}

export const sleep = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

/** Monotonic per-stream camera frame counter; `seq` only advances on a fresh frame. */
export interface FrameClock {
  seq: number;
  captureMs: number;
  mediaTime: number;
}

export const newFrameClock = (): FrameClock => ({ seq: 0, captureMs: 0, mediaTime: -1 });

/** Counts presented frames via requestVideoFrameCallback; false when the browser lacks it. */
export function watchVideoFrames(
  video: HTMLVideoElement,
  clock: () => FrameClock,
  active: () => boolean,
): boolean {
  if (typeof video.requestVideoFrameCallback !== "function") return false;
  const onFrame = (now: number) => {
    if (!active()) return;
    const current = clock();
    current.seq += 1;
    current.captureMs = now;
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
  return true;
}

/** Fallback when frame callbacks are missing: treat any `currentTime` advance as a new frame. */
export function tickByMediaTime(video: HTMLVideoElement, clock: FrameClock): void {
  if (video.currentTime === clock.mediaTime) return;
  clock.mediaTime = video.currentTime;
  clock.seq += 1;
  clock.captureMs = performance.now();
}

export function CheckpointDownloads({ downloads }: { readonly downloads: LiveDownloadFile[] }) {
  return (
    <section aria-label="Download checkpoints" className={`flex flex-col gap-2 ${PANEL}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-fg text-sm">Download Checkpoints</span>
        <span className="text-fg-muted text-meta">
          Direct download for local M5 Pro / Localizer porting
        </span>
      </div>
      <div className="flex flex-wrap gap-2">
        {downloads.map((item) => (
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
  );
}

interface LiveReadoutProps {
  readonly frame: LiveFrameResponse | null;
  readonly history: readonly ThreatSample[];
  readonly thresholds: Thresholds;
  readonly fps: number | null;
  readonly temporal: boolean;
}

export function LiveReadout({ frame, fps, temporal, history, thresholds }: LiveReadoutProps) {
  const yoloCount = `${frame?.before_detections.length ?? 0} → ${frame?.after_detections.length ?? 0}`;
  return (
    <section aria-label="Live readout" className={`flex flex-col gap-3 ${PANEL}`}>
      <div className="flex min-h-6 flex-wrap items-center gap-2">
        <Pill tone={frame ? (frame.flagged ? "danger" : "success") : "neutral"} dot>
          {frame ? (frame.flagged ? "Patch detected" : "Clean") : "Ready"}
        </Pill>
        {frame && temporal && frame.track_state && frame.track_state !== "clean" ? (
          <Pill size="sm" tone={trackStateTone(frame.track_state)} dot>
            {TRACK_STATE_LABELS[frame.track_state]}
          </Pill>
        ) : null}
        <span className="text-fg-muted text-meta">
          {frame
            ? `${frame.mode === "cascade" ? "Fable" : frame.mode === "haiku" ? "Haiku" : "Opus"} · ${FILL_LABELS[frame.fill]} · dilation ${frame.dilation_px} px · pixel ${frame.pixel_threshold.toFixed(2)}`
            : "Start the webcam, start an RTSP stream, or upload a photo to see live patch detection."}
        </span>
        {frame && <DetectionDiffBar frame={frame} />}
      </div>
      {frame ? (
        <div className="grid items-center gap-4 lg:grid-cols-[3fr_2fr]">
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3 [&_dd]:font-sans">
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
          <ThreatSparkline frame={frame} history={history} thresholds={thresholds} />
        </div>
      ) : null}
    </section>
  );
}

export function LiveStatus({
  state,
  reload,
  selectedVersion,
  thresholds,
  error,
  onDismiss,
}: {
  readonly state: Resource<LiveDefenseStatus>;
  readonly reload: () => Promise<void>;
  readonly selectedVersion: string | undefined;
  readonly thresholds: Thresholds;
  readonly error: string | null;
  readonly onDismiss: () => void;
}) {
  const status = state.status === "ready" ? state.data : null;
  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold text-title">Live Webcam Defense</h2>
        {status ? (
          <>
            <Pill size="sm" tone={status.ready ? "success" : "warning"} dot>
              {status.ready ? `Frozen ${selectedVersion ?? ""} ready` : "Not ready"}
            </Pill>
            <Pill size="sm" title={status.git_head ?? undefined}>
              {status.device} · {status.models_loaded ? "loaded" : "lazy"} · thr@5{" "}
              {formatScore(thresholds.recall)} · thr@1 {formatScore(thresholds.strict)}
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
          onDismiss={onDismiss}
        />
      ) : null}
    </>
  );
}

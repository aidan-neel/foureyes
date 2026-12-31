import type { LiveFrameParams } from "../../api/client";
import type {
  HeatmapStyle,
  LiveDefenseStatus,
  LiveFill,
  LiveFrameResponse,
  LiveGate,
  LiveMode,
  LiveVersion,
  LiveVersionInfo,
} from "../../api/schema";
import type { Option } from "../ui/segmented";

export interface LiveOptions {
  readonly version: LiveVersion | null;
  readonly mode: LiveMode;
  readonly gate: LiveGate;
  readonly fill: LiveFill;
  readonly heatmapStyle: HeatmapStyle;
  readonly dilation: string;
  readonly pixelThreshold: string;
  readonly runYolo: boolean;
  readonly temporal: boolean;
}

export const DEFAULT_OPTIONS: LiveOptions = {
  version: null,
  mode: "cascade",
  gate: "recall",
  fill: "gray",
  heatmapStyle: "ember",
  dilation: "12",
  pixelThreshold: "0.15",
  runYolo: true,
  temporal: true,
};

export const LAYERS = [
  { value: "camera", label: "Camera" },
  { value: "defended", label: "Defended" },
  { value: "heatmap", label: "Heatmap" },
  { value: "xray", label: "X-ray" },
] as const;
export type Layer = (typeof LAYERS)[number]["value"];

export const MODES: readonly Option<LiveMode>[] = [
  { value: "cascade", label: "Fable" },
  { value: "fast", label: "Opus, 142 FPS" },
  { value: "haiku", label: "Haiku, 570 FPS" },
];

export const GATES: readonly Option<LiveGate>[] = [
  { value: "recall", label: "High" },
  { value: "strict", label: "Strict" },
];

/** The same two where no label stands beside them. */
export const GATE_PICKS: readonly Option<LiveGate>[] = [
  { value: "recall", label: "High sensitivity" },
  { value: "strict", label: "Strict" },
];

export const FILLS: readonly Option<LiveFill>[] = [
  { value: "gray", label: "Gray" },
  { value: "svd80", label: "SVD 80%" },
  { value: "bleed", label: "Seamless" },
  { value: "blur", label: "Blur" },
  { value: "telea", label: "Telea" },
];

export const HEATMAPS: readonly Option<HeatmapStyle>[] = [
  { value: "ember", label: "Ember" },
  { value: "spectral", label: "Spectral" },
  { value: "contour", label: "Contour" },
  { value: "phosphor", label: "Phosphor" },
];

export const DILATIONS: readonly Option<string>[] = ["0", "4", "12", "20"].map((value) => ({
  value,
  label: `${value} px`,
}));

export const PIXEL_THRESHOLDS: readonly Option<string>[] = ["0.10", "0.15", "0.20", "0.30"].map(
  (value) => ({ value, label: value }),
);

export interface ResolvedOptions {
  readonly version: LiveVersionInfo | null;
  readonly mode: LiveMode;
}

export function resolveOptions(
  options: LiveOptions,
  status: LiveDefenseStatus | null,
): ResolvedOptions {
  const versions = status?.available_versions ?? [];
  const wanted = options.version ?? status?.default_version;
  const version = versions.find((item) => item.id === wanted) ?? versions[0] ?? null;
  const mode = options.mode === "haiku" && !version?.has_haiku ? "fast" : options.mode;
  return { version, mode };
}

export type FrameParams = Omit<LiveFrameParams, "sessionId" | "sourceSeq" | "captureMs">;

export function frameParams(
  options: LiveOptions,
  { version, mode }: ResolvedOptions,
  xray: boolean,
): FrameParams {
  return {
    ...(version ? { version: version.id } : {}),
    mode,
    gate: options.gate,
    fill: options.fill,
    heatmapStyle: options.heatmapStyle,
    xray,
    dilationPx: Number(options.dilation),
    pixelThreshold: Number(options.pixelThreshold),
    runYolo: options.runYolo,
    temporal: options.temporal,
  };
}

export interface ScoreSample {
  readonly id: number;
  readonly score: number;
  readonly latency: number;
}

export const HISTORY_LENGTH = 90;

export function appendSample(history: readonly ScoreSample[], frame: LiveFrameResponse) {
  const sample = {
    id: (history.at(-1)?.id ?? 0) + 1,
    score: frame.score,
    latency: frame.latency_ms,
  };
  return [...history.slice(1 - HISTORY_LENGTH), sample];
}

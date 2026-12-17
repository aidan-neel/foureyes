import { SegmentedControl } from "@neel-ui/react";
import type { TrackState } from "../api/schema";

export const TRACK_STATE_LABELS = {
  confirmed: "CONFIRMED",
  coasting: "COASTING (motion)",
  tentative: "TENTATIVE",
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
  fast: "Sonnet (142 FPS)",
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
  blur: "Blur",
  telea: "Telea",
} as const;
const FILL_VALUES = ["gray", "svd80", "blur", "telea"] as const;
export const FILL_OPTIONS = FILL_VALUES.map((value) => ({
  value,
  label: FILL_LABELS[value],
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
        fullWidth
        options={options}
        value={value}
        onValueChange={onChange}
      />
    </div>
  );
}

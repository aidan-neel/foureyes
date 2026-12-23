import { Pill, SegmentedControl } from "@neel-ui/react";
import { useState } from "react";
import type { LiveVersion, LiveXRayPayload } from "../api/schema";
import { PANEL } from "./live-defense-parts";
import { ZoomImage } from "./media";

type XRayView = "composite" | "split";

const VIEW_OPTIONS: readonly { readonly value: XRayView; readonly label: string }[] = [
  { value: "composite", label: "Tri-Channel" },
  { value: "split", label: "Split 3-Up" },
];

const DRIVER_META: Record<
  string,
  { readonly label: string; readonly tone: "neutral" | "accent" | "warning" | "success" }
> = {
  consensus: { label: "All 3 branches", tone: "accent" },
  rgb: { label: "RGB Vision", tone: "neutral" },
  yolo: { label: "YOLO11n Anomaly", tone: "warning" },
  forensics: { label: "SafeForensics", tone: "accent" },
  none: { label: "Clean", tone: "success" },
};

interface BranchMetric {
  readonly key: string;
  readonly name: string;
  readonly swatch: string;
  readonly share: number;
  readonly score: number | null | undefined;
  readonly peak: number | null | undefined;
}

function formatLogit(value: number | null | undefined): string {
  if (value === null || value === undefined) return "–";
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
}

function BranchMeter({
  item,
  compact = false,
}: {
  readonly item: BranchMetric;
  readonly compact?: boolean;
}) {
  const pct = Math.max(0, Math.min(100, Math.round(item.share * 100)));
  const peakPct =
    item.peak === null || item.peak === undefined ? "–" : `${Math.round(item.peak * 100)}%`;

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className="inline-block h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: item.swatch }}
            aria-hidden="true"
          />
          <span className="font-medium text-fg text-sm">{item.name}</span>
        </div>
        <span className="font-semibold text-fg text-sm tabular-nums">{pct}%</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-line)]">
        <div
          className="h-full rounded-full transition-[width] duration-150"
          style={{ width: `${pct}%`, backgroundColor: item.swatch }}
        />
      </div>
      <div className="flex items-center justify-between gap-2 text-fg-muted text-meta tabular-nums">
        <span>Logit {formatLogit(item.score)}</span>
        {!compact ? <span>Peak {peakPct}</span> : null}
      </div>
    </div>
  );
}

export interface XRayInspectorProps {
  readonly xray: LiveXRayPayload | null;
  readonly enabled: boolean;
  readonly version?: LiveVersion | undefined;
}

export function XRayInspector({ xray, enabled, version }: XRayInspectorProps) {
  const [view, setView] = useState<XRayView>("composite");

  if (!enabled) return null;

  const driver = xray ? (DRIVER_META[xray.dominant_branch] ?? DRIVER_META.rgb) : null;
  const branches: readonly BranchMetric[] = xray
    ? [
        {
          key: "rgb",
          name: "RGB Vision",
          swatch: "#38d8f8",
          share: xray.rgb_share,
          score: xray.rgb_score,
          peak: xray.rgb_peak,
        },
        {
          key: "yolo",
          name: "YOLO11n Anomaly",
          swatch: "#fabc26",
          share: xray.yolo_share,
          score: xray.yolo_score,
          peak: xray.yolo_peak,
        },
        {
          key: "forensics",
          name: "SafeForensics",
          swatch: "#f458a8",
          share: xray.forensic_share,
          score: xray.forensic_score,
          peak: xray.forensic_peak,
        },
      ]
    : [];

  return (
    <section aria-label="Evidence X-Ray" className={`flex flex-col gap-3.5 ${PANEL}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="font-semibold text-fg text-sm">Evidence X-Ray</h3>
          {driver ? (
            <Pill size="sm" tone={driver.tone} dot>
              {driver.label}
            </Pill>
          ) : null}
          {xray?.supported && xray.fusion_boost >= 0.25 ? (
            <Pill size="sm" tone="accent">
              +{xray.fusion_boost.toFixed(2)} evidence boost
            </Pill>
          ) : null}
          {xray &&
          xray.cascade_used_secondary !== null &&
          xray.cascade_used_secondary !== undefined ? (
            <span className="text-fg-muted text-meta">
              {xray.cascade_used_secondary ? "Cascade 2-stage" : "Primary 1-stage"}
            </span>
          ) : null}
        </div>
        {xray?.supported ? (
          <SegmentedControl size="sm" options={VIEW_OPTIONS} value={view} onValueChange={setView} />
        ) : null}
      </div>

      {!xray ? (
        <p className="text-fg-muted text-meta">
          Start the webcam, start an RTSP stream, or upload a photo to decompose live RGB, YOLO11n
          anomaly, and SafeForensics branch evidence.
        </p>
      ) : !xray.supported ? (
        <div className="grid items-start gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <ZoomImage
            src={xray.rgb_jpeg_b64}
            title="RGB Vision optical plate"
            aspect="aspect-[4/3]"
          />
          <div className="flex flex-col gap-2 rounded-md bg-surface p-3.5">
            <p className="font-medium text-fg text-sm">Single-branch RGB detector</p>
            <p className="text-fg-muted text-meta">
              Defense {version ?? ""} uses a pure-RGB backbone without YOLO11n anomaly or
              SafeForensics heads. Switch to v13 or v12 for full 3-branch Evidence X-Ray.
            </p>
            <div className="mt-1 flex items-center justify-between border-[var(--color-line)] border-t pt-2.5 text-fg-muted text-meta tabular-nums">
              <span>RGB logit {formatLogit(xray.rgb_score)}</span>
              <span>Peak {Math.round(xray.rgb_peak * 100)}%</span>
            </div>
          </div>
        </div>
      ) : view === "composite" ? (
        <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
          <ZoomImage
            src={xray.composite_jpeg_b64}
            title="Tri-Channel composite · Cyan RGB · Amber YOLO11n · Rose Forensics"
            aspect="aspect-[4/3]"
          />
          <div className="flex flex-col gap-3.5 rounded-md bg-surface p-3.5">
            <div className="flex flex-col gap-3">
              {branches.map((item) => (
                <BranchMeter key={item.key} item={item} />
              ))}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-[var(--color-line)] border-t pt-2.5 text-fg-muted text-meta tabular-nums">
              <span>Fused logit {formatLogit(xray.fused_score)}</span>
              <span>
                Fusion boost {xray.fusion_boost >= 0 ? "+" : ""}
                {xray.fusion_boost.toFixed(2)}
              </span>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-3.5">
          <div className="grid gap-4 md:grid-cols-3">
            <ZoomImage
              src={xray.rgb_jpeg_b64}
              title={`RGB Vision (${Math.round(xray.rgb_share * 100)}%)`}
              aspect="aspect-[4/3]"
            />
            <ZoomImage
              src={xray.yolo_jpeg_b64 ?? null}
              title={`YOLO11n Anomaly (${Math.round(xray.yolo_share * 100)}%)`}
              aspect="aspect-[4/3]"
            />
            <ZoomImage
              src={xray.forensic_jpeg_b64 ?? null}
              title={`SafeForensics (${Math.round(xray.forensic_share * 100)}%)`}
              aspect="aspect-[4/3]"
            />
          </div>
          <div className="grid gap-3 rounded-md bg-surface p-3 sm:grid-cols-3">
            {branches.map((item) => (
              <BranchMeter key={item.key} item={item} compact />
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

import { useId } from "react";
import type {
  LiveDefenseStatus,
  LiveFrameResponse,
  LiveMode,
  LiveVersionInfo,
} from "../api/schema";

export interface ThreatSample {
  readonly id: number;
  readonly score: number;
  readonly secondary: boolean | null | undefined;
}

export function appendSample(history: readonly ThreatSample[], frame: LiveFrameResponse) {
  const sample = {
    id: (history.at(-1)?.id ?? 0) + 1,
    score: frame.score,
    secondary: frame.cascade_used_secondary ?? frame.xray?.cascade_used_secondary,
  };
  return [...history.slice(-59), sample];
}

export interface Thresholds {
  recall: number | null;
  strict: number | null;
}

export function modelThresholds(
  mode: LiveMode,
  version: LiveVersionInfo | null,
  status: LiveDefenseStatus | null,
): Thresholds {
  if (mode === "haiku") {
    return { recall: version?.haiku_thr_at_5 ?? null, strict: version?.haiku_thr_at_1 ?? null };
  }
  if (mode === "fast") {
    return { recall: version?.fast_thr_at_5 ?? null, strict: version?.fast_thr_at_1 ?? null };
  }
  return {
    recall: version?.thr_at_5 ?? status?.thr_at_5 ?? null,
    strict: version?.thr_at_1 ?? status?.thr_at_1 ?? null,
  };
}

interface ThreatProps {
  readonly frame: LiveFrameResponse;
  readonly thresholds: Thresholds;
  readonly history: readonly ThreatSample[];
}

export function ThreatSparkline({ frame, thresholds, history }: ThreatProps) {
  const clip = useId();
  const latest = history.at(-1);
  if (!latest) return null;

  const gates = { ...thresholds, [frame.gate]: frame.threshold };
  const margin = frame.score - frame.threshold;
  const signed = `${margin >= 0 ? "+" : ""}${margin.toFixed(2)}`;
  const scores = history.map((point) => point.score);
  const high = Math.max(
    gates.strict ?? frame.threshold,
    gates.recall ?? frame.threshold,
    ...scores,
  );
  const low = Math.min(gates.strict ?? frame.threshold, gates.recall ?? frame.threshold, ...scores);
  const y = (score: number) => 32 + (((high + low) / 2 - score) * 44) / Math.max(high - low, 1);
  const gateY = y(frame.threshold);
  const points = history.map((point, i) => ({
    ...point,
    x: history.length === 1 ? 50 : (100 * i) / (history.length - 1),
    y: y(point.score),
  }));
  const path = points
    .map(({ x, y }, i) => {
      const prev = points[i - 1];
      if (!prev) return `M${x},${y}`;
      const mid = (prev.x + x) / 2;
      return `C${mid},${prev.y} ${mid},${y} ${x},${y}`;
    })
    .join(" ");
  const labelGap =
    gates.strict !== null && gates.recall !== null
      ? Math.max(0, (16 - Math.abs(y(gates.strict) - y(gates.recall))) / 2)
      : 0;

  return (
    <figure className="min-w-0 text-meta tabular-nums">
      <figcaption className="flex flex-wrap items-center justify-between gap-x-2 text-fg-muted">
        <span>
          Threat margin <strong className="ml-1 font-semibold text-fg">{signed}</strong>
        </span>
        {latest.secondary != null && (
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`size-1.5 rounded-full ${latest.secondary ? "bg-primary" : "bg-fg-muted"}`}
            />
            {latest.secondary ? "Full cascade" : "Primary only"}
          </span>
        )}
      </figcaption>
      <div className="relative mr-10 ml-1 h-16">
        <svg
          role="img"
          aria-label={`Threat score, ${history.length} frame${history.length === 1 ? "" : "s"}. Margin ${signed} at ${frame.gate} gate.`}
          className="size-full overflow-visible text-primary"
        >
          <title>Threat score</title>
          <defs>
            <clipPath id={clip}>
              <rect width="100%" height={gateY} />
            </clipPath>
          </defs>
          {(["recall", "strict"] as const).map((key) => {
            const threshold = gates[key];
            if (threshold === null) return null;
            const top = y(threshold);
            return (
              <g key={key} className={key === frame.gate ? "text-fg" : "text-fg-muted"}>
                <line
                  x2="100%"
                  y1={top}
                  y2={top}
                  stroke="currentColor"
                  strokeDasharray="4 4"
                  opacity={key === frame.gate ? 0.6 : 0.3}
                />
                <text
                  x="100%"
                  dx="7"
                  y={top + (key === "strict" ? -labelGap : labelGap)}
                  dominantBaseline="central"
                  fill="currentColor"
                >
                  {key === "strict" ? "@1%" : "@5%"}
                </text>
              </g>
            );
          })}
          {history.length === 1 ? (
            <line
              x1="50%"
              x2="50%"
              y1={gateY}
              y2={y(frame.score)}
              stroke="currentColor"
              strokeWidth="3"
              strokeLinecap="round"
            />
          ) : (
            <svg
              aria-hidden="true"
              viewBox="0 0 100 64"
              preserveAspectRatio="none"
              overflow="visible"
            >
              <path
                d={`${path} L100,64 H0 Z`}
                clipPath={`url(#${clip})`}
                fill="currentColor"
                opacity="0.16"
              />
              <path
                d={path}
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          )}
          {points.map((point) => {
            const last = latest.id === point.id;
            if (!last && point.secondary == null) return null;
            return (
              <circle
                key={point.id}
                cx={`${point.x}%`}
                cy={point.y}
                r={last ? 4 : 2.25}
                className={
                  point.secondary === false
                    ? "fill-fg-muted stroke-chrome"
                    : "fill-primary stroke-chrome"
                }
              >
                <title>
                  {point.score.toFixed(2)}
                  {point.secondary == null
                    ? ""
                    : point.secondary
                      ? " · Full cascade"
                      : " · Primary only"}
                </title>
              </circle>
            );
          })}
        </svg>
      </div>
    </figure>
  );
}

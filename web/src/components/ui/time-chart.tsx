import { type PointerEvent, useId, useRef, useState } from "react";
import { cx } from "../../lib/cx";
import { useSize } from "../../lib/use-size";

interface TimeChartProps {
  readonly label: string;
  readonly values: readonly number[];
  /** The number of samples across the full width. */
  readonly slots: number;
  readonly format: (value: number) => string;
  readonly limit?: number;
  readonly floor?: number;
  readonly color: string;
  /** The color past the limit. */
  readonly overColor?: string;
  readonly className?: string;
}

const PAD = { top: 10, right: 44, bottom: 10 } as const;
const STEPS = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];

function ticksBetween(low: number, high: number) {
  const step = STEPS.find((size) => (high - low) / size <= 4) ?? 2000;
  const ticks = [];
  for (let tick = Math.ceil(low / step) * step; tick <= high; tick += step) ticks.push(tick);
  return ticks;
}

/** A value over the last frames, newest on the right, with a hover readout. */
export function TimeChart({
  label,
  values,
  slots,
  format,
  limit,
  floor,
  color,
  overColor = color,
  className,
}: TimeChartProps) {
  const id = useId();
  const shade = (part: "over" | "under") =>
    part === "over" && limit !== undefined ? overColor : color;
  const colorOf = (value: number) =>
    shade(limit !== undefined && value >= limit ? "over" : "under");
  const box = useRef<HTMLDivElement>(null);
  const { width, height } = useSize(box);
  const [hover, setHover] = useState<number | null>(null);
  const known = [...values, ...(limit === undefined ? [] : [limit])];
  const low = Math.min(floor ?? known[0] ?? 0, ...known);
  const high = Math.max(low + 1, ...known);
  const right = Math.max(1, width - PAD.right);
  const bottom = height - PAD.bottom;
  const x = (index: number) => right - ((values.length - 1 - index) / (slots - 1)) * right;
  const y = (value: number) => bottom - ((value - low) / (high - low)) * (bottom - PAD.top);
  const line = values
    .map((value, index) => `${index === 0 ? "M" : "L"}${x(index)},${y(value)}`)
    .join("");
  const base = limit === undefined ? bottom : y(limit);
  const area = `${line}L${right},${base}L${x(0)},${base}Z`;
  const last = values.at(-1);
  const read =
    hover === null ? null : Math.round(values.length - 1 - (right - hover) * ((slots - 1) / right));
  const picked = read === null ? undefined : values[Math.max(0, Math.min(values.length - 1, read))];
  const pickedX = read === null ? 0 : x(Math.max(0, Math.min(values.length - 1, read)));

  return (
    <div
      ref={box}
      role="img"
      aria-label={`${label}, ${last === undefined ? "no data" : format(last)}`}
      className={cx("relative min-h-0 overflow-hidden", className)}
      onPointerMove={(event: PointerEvent<HTMLDivElement>) =>
        setHover(event.clientX - event.currentTarget.getBoundingClientRect().left)
      }
      onPointerLeave={() => setHover(null)}
    >
      <svg width={width} height={height} className="absolute inset-0" aria-hidden="true">
        {ticksBetween(low, high).map((tick) => (
          <g key={tick}>
            <line x2={right} y1={y(tick)} y2={y(tick)} className="stroke-line" />
            {limit !== undefined && Math.abs(y(tick) - y(limit)) < 12 ? null : (
              <text x={width - 4} y={y(tick) + 4} textAnchor="end" className="fill-dim text-small">
                {tick}
              </text>
            )}
          </g>
        ))}
        {values.length > 1 ? (
          <>
            <defs>
              <clipPath id={`${id}-over`}>
                <rect width={width} height={Math.max(0, base)} />
              </clipPath>
              <clipPath id={`${id}-under`}>
                <rect y={base} width={width} height={Math.max(0, height - base)} />
              </clipPath>
            </defs>
            {(limit === undefined ? (["over"] as const) : (["over", "under"] as const)).map(
              (part) => (
                <g key={part} clipPath={`url(#${id}-${part})`}>
                  <path d={area} fill={shade(part)} opacity="0.24" />
                  <path
                    d={line}
                    fill="none"
                    stroke={shade(part)}
                    strokeWidth="2"
                    strokeLinejoin="round"
                  />
                </g>
              ),
            )}
          </>
        ) : null}
        {limit === undefined ? null : (
          <>
            <line
              x2={right}
              y1={y(limit)}
              y2={y(limit)}
              className="stroke-faint"
              strokeDasharray="3 3"
            />
            <rect
              x={width - 40}
              y={y(limit) - 9}
              width="38"
              height="18"
              rx="5"
              className="fill-active"
            />
            <text
              x={width - 21}
              y={y(limit) + 4}
              textAnchor="middle"
              className="fill-ink text-small"
            >
              Limit
            </text>
          </>
        )}
        {last === undefined ? null : (
          <circle
            cx={right}
            cy={y(last)}
            r="4"
            fill={colorOf(last)}
            className="stroke-card"
            strokeWidth="2"
          />
        )}
        {picked === undefined ? null : (
          <>
            <line x1={pickedX} x2={pickedX} y2={height} className="stroke-faint" />
            <circle
              cx={pickedX}
              cy={y(picked)}
              r="4"
              fill={colorOf(picked)}
              className="stroke-card"
              strokeWidth="2"
            />
          </>
        )}
      </svg>
      {picked === undefined ? null : (
        <span
          className="pointer-events-none absolute top-1 -translate-x-1/2 rounded-sm bg-raised px-1.5 text-small font-medium text-ink tabular-nums shadow-(--panel-shadow)"
          style={{ left: Math.max(24, Math.min(right - 8, pickedX)) }}
        >
          {format(picked)}
        </span>
      )}
    </div>
  );
}

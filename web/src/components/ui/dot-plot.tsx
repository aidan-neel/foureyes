import { cx } from "../../lib/cx";
import { formatRate } from "../../lib/format";

interface Dot {
  readonly key: string;
  readonly value: number;
}

export interface DotRow {
  readonly label: string;
  readonly dots: readonly Dot[];
}

interface DotPlotProps {
  readonly rows: readonly DotRow[];
  readonly from: number;
  readonly to: number;
  readonly step: number;
  readonly chosen: string;
  readonly onChoose: (key: string) => void;
}

const rowClass = "grid grid-cols-[64px_1fr_52px] items-center gap-3";

/** One row per test and one dot per version, so that versions compare along a shared axis. */
export function DotPlot({ rows, from, to, step, chosen, onChoose }: DotPlotProps) {
  const left = (value: number) => `${((value - from) / (to - from)) * 100}%`;
  const ticks = Array.from(
    { length: Math.round((to - from) / step) + 1 },
    (_, index) => from + index * step,
  );
  return (
    <div className="flex flex-col tabular-nums touch:text-[15px]">
      {rows.map(({ label, dots }) => {
        const own = dots.find(({ key }) => key === chosen);
        return (
          <div key={label} className={cx(rowClass, "h-9 touch:h-11")}>
            <span className="text-soft">{label}</span>
            <span className="relative h-full">
              <span className="absolute inset-x-0 top-1/2 h-px bg-line" />
              {ticks.map((tick) => (
                <span
                  key={tick}
                  className="absolute inset-y-0 w-px bg-line"
                  style={{ left: left(tick) }}
                />
              ))}
              {dots.map(({ key, value }) => (
                <button
                  key={key}
                  type="button"
                  aria-label={`${key}, ${label}, ${formatRate(value)}`}
                  aria-pressed={key === chosen}
                  onClick={() => onChoose(key)}
                  style={{ left: left(value) }}
                  className="group absolute top-1/2 grid size-6 -translate-1/2 place-items-center rounded-full transition-[left] duration-300 ease-out hover:z-20 aria-pressed:z-10"
                >
                  <span
                    className={cx(
                      "rounded-full ring-2 ring-canvas transition-[width,height,background-color] duration-200",
                      key === chosen ? "size-3.5 bg-brand" : "size-2.5 bg-faint",
                    )}
                  />
                  <span className="pointer-events-none absolute bottom-full rounded-sm bg-raised px-1.5 text-small font-medium whitespace-nowrap text-ink opacity-0 shadow-(--panel-shadow) group-hover:opacity-100">
                    {key} {formatRate(value)}
                  </span>
                </button>
              ))}
            </span>
            <span className="text-right font-medium text-ink">{formatRate(own?.value)}</span>
          </div>
        );
      })}
      <div className={cx(rowClass, "h-5 text-small text-dim")} aria-hidden="true">
        <span />
        <span className="relative h-full">
          {ticks.map((tick) => (
            <span key={tick} className="absolute -translate-x-1/2" style={{ left: left(tick) }}>
              {Math.round(tick * 100)}%
            </span>
          ))}
        </span>
      </div>
    </div>
  );
}

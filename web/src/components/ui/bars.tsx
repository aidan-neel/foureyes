import type { ReactNode } from "react";
import { cx } from "../../lib/cx";
import { formatPercent } from "../../lib/format";

interface BarProps {
  readonly value: number | null | undefined;
  readonly color: string;
  readonly className?: string;
}

export function Bar({ value, color, className = "h-1.5" }: BarProps) {
  return (
    <span className={cx("block overflow-hidden rounded-[2px] bg-field", className)}>
      <span
        className="grow-in block h-full rounded-[2px] transition-[width] duration-300 ease-out"
        style={{ width: `${(value ?? 0) * 100}%`, backgroundColor: color }}
      />
    </span>
  );
}

export function Key({ color, children }: { readonly color: string; readonly children: ReactNode }) {
  return (
    <span className="flex items-center gap-1.5 text-small whitespace-nowrap text-dim">
      <span className="h-1.5 w-3 rounded-[2px]" style={{ backgroundColor: color }} />
      {children}
    </span>
  );
}

export interface PairedRow {
  readonly key: string;
  readonly name: string;
  readonly note?: string | undefined;
  readonly values: readonly [number | undefined, number | undefined];
  readonly result?: ReactNode;
  readonly selected?: boolean;
  readonly onSelect?: () => void;
}

interface PairedBarsProps {
  readonly rows: readonly PairedRow[];
  readonly colors: readonly [string, string];
}

/** Two rates for each model, one bar above the other. */
export function PairedBars({ rows, colors }: PairedBarsProps) {
  return (
    <ul className="-mx-2 flex flex-col">
      {rows.map(({ key, name, note, values, result, selected, onSelect }) => (
        <li
          key={key}
          className={cx(
            "relative grid grid-cols-[84px_1fr_44px_auto] items-center gap-3 px-2 py-1.5 tabular-nums transition-colors duration-100 touch:py-2.5 touch:text-[15px]",
            onSelect && !selected && "hover:bg-hover",
            selected && "bg-field shadow-[inset_2px_0_0_var(--brand)]",
          )}
        >
          <span className="min-w-0">
            {onSelect ? (
              <button
                type="button"
                aria-pressed={selected}
                onClick={onSelect}
                className="block font-medium text-ink after:absolute after:inset-0 focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:outline-ink"
              >
                {name}
              </button>
            ) : (
              <span className="block font-medium text-ink">{name}</span>
            )}
            {note ? <span className="block text-small text-dim">{note}</span> : null}
          </span>
          <span className="flex flex-col gap-1.5">
            {colors.map((color, index) => (
              <Bar
                key={color}
                value={values[index]}
                color={color}
                className={cx("h-2.5", selected && "bg-active")}
              />
            ))}
          </span>
          <span className="flex flex-col text-right text-small leading-4 text-soft">
            <span>{formatPercent(values[0])}</span>
            <span className="font-medium text-ink">{formatPercent(values[1])}</span>
          </span>
          {result ? <span className="w-19 text-right">{result}</span> : null}
        </li>
      ))}
    </ul>
  );
}

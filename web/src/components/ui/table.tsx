import type { ReactNode } from "react";
import { cx } from "../../lib/cx";

export interface TableRow {
  readonly key: string;
  readonly cells: readonly ReactNode[];
  readonly onSelect?: () => void;
  readonly selected?: boolean;
}

interface DataTableProps {
  readonly label: string;
  /** The first column names the row, so it is the only one set to the left. */
  readonly head: readonly string[];
  readonly rows: readonly TableRow[];
}

export function DataTable({ label, head, rows }: DataTableProps) {
  return (
    <div className="no-scrollbar mx-[calc(var(--pad)*-1)] overflow-x-auto">
      <table
        aria-label={label}
        className="w-full text-right whitespace-nowrap tabular-nums touch:text-[15px]"
      >
        <thead className="text-small text-dim">
          <tr className="h-8 border-y border-line bg-hover first:border-t-(length:--head-line,1px)">
            {head.map((name) => (
              <th
                key={name}
                scope="col"
                className="px-2 font-normal first:pl-(--pad) first:text-left last:pr-(--pad)"
              >
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ key, cells, onSelect, selected }) => (
            <tr
              key={key}
              className={cx(
                "relative h-9 border-t border-line text-soft first:border-t-0 transition-colors duration-100 touch:h-12",
                onSelect && !selected && "hover:bg-hover",
                selected && "bg-active",
              )}
            >
              {cells.map((cell, index) =>
                index === 0 ? (
                  <th
                    key={head[index]}
                    scope="row"
                    className="pr-2 pl-(--pad) text-left font-normal text-ink"
                  >
                    {onSelect ? (
                      <button
                        type="button"
                        aria-pressed={selected}
                        onClick={onSelect}
                        className="text-left after:absolute after:inset-0 focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:outline-ink"
                      >
                        {cell}
                      </button>
                    ) : (
                      cell
                    )}
                  </th>
                ) : (
                  <td key={head[index]} className="px-2 last:pr-(--pad)">
                    {cell}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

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
    <div className="no-scrollbar -mx-2 overflow-x-auto max-md:-mx-5 max-md:px-3">
      <table
        aria-label={label}
        className="w-full text-right whitespace-nowrap tabular-nums max-md:text-[15px]"
      >
        <thead className="text-dim">
          <tr className="h-7">
            {head.map((name) => (
              <th key={name} scope="col" className="px-2 font-normal first:text-left">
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
                "relative h-9 text-soft transition-colors duration-100 max-md:h-12",
                onSelect && !selected && "hover:bg-hover",
                selected && "bg-active",
              )}
            >
              {cells.map((cell, index) =>
                index === 0 ? (
                  <th
                    key={head[index]}
                    scope="row"
                    className="rounded-l-lg px-2 text-left font-medium text-ink"
                  >
                    {onSelect ? (
                      <button
                        type="button"
                        aria-pressed={selected}
                        onClick={onSelect}
                        className="text-left after:absolute after:inset-0 after:rounded-lg focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:outline-ink"
                      >
                        {cell}
                      </button>
                    ) : (
                      cell
                    )}
                  </th>
                ) : (
                  <td key={head[index]} className="px-2 last:rounded-r-lg">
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

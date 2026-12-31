import type { ReactNode } from "react";
import { cx } from "../../lib/cx";

interface ChoiceCardProps {
  readonly title: string;
  readonly detail: ReactNode;
  readonly mark?: ReactNode;
  readonly selected: boolean;
  readonly onSelect: () => void;
  readonly children?: ReactNode;
}

/** One of a row of cards that switch the picture and report on it at the same time. */
export function ChoiceCard({ title, detail, mark, selected, onSelect, children }: ChoiceCardProps) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className={cx(
        "min-w-0 rounded-[10px] border px-3 py-2 text-left transition-colors duration-100 touch:py-2.5 touch:text-[15px]",
        selected
          ? "border-edge bg-active"
          : "border-line bg-card shadow-(--card-shadow) hover:bg-hover",
      )}
    >
      <span className="flex items-center justify-between gap-2">
        <span className="truncate font-medium text-ink">{title}</span>
        {mark}
      </span>
      <span className="block truncate text-dim tabular-nums touch:text-[13px]">{detail}</span>
      {children}
    </button>
  );
}

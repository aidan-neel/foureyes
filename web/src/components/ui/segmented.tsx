import {
  SegmentedControl,
  SegmentedControlIndicator,
  SegmentedControlItem,
} from "@ui-sdk/react/segmented-control";
import { cx } from "../../lib/cx";

export interface Option<Value extends string> {
  readonly value: Value;
  readonly label: string;
}

interface SegmentedProps<Value extends string> {
  readonly label: string;
  readonly options: readonly Option<Value>[];
  readonly value: Value;
  readonly onChange: (value: Value) => void;
  readonly fill?: boolean;
  readonly className?: string;
}

/** Plain words in a row. A gray pill slides under the chosen one. */
export function Segmented<Value extends string>({
  label,
  options,
  value,
  onChange,
  fill = false,
  className,
}: SegmentedProps<Value>) {
  return (
    <SegmentedControl
      aria-label={label}
      value={value}
      onValueChange={(next) => {
        const picked = options.find((option) => option.value === next);
        if (picked) onChange(picked.value);
      }}
      className={cx("relative isolate flex min-w-0 items-center gap-0.5", className)}
    >
      <SegmentedControlIndicator className="absolute top-(--segmented-control-indicator-top) left-(--segmented-control-indicator-left) -z-1 h-(--segmented-control-indicator-height) w-(--segmented-control-indicator-width) rounded-md bg-active transition-[left,width] duration-200 ease-[cubic-bezier(0.2,0.8,0.2,1)] data-[activation-direction=none]:transition-none motion-reduce:transition-none touch:rounded-[10px]" />
      {options.map((option) => (
        <SegmentedControlItem
          key={option.value}
          value={option.value}
          className={cx(
            "h-7 rounded-md px-2.5 text-body whitespace-nowrap text-dim transition-colors duration-100 hover:text-ink data-checked:text-ink touch:h-11 touch:rounded-[10px] touch:px-3.5 touch:text-[15px]",
            fill && "flex-1",
          )}
        >
          {option.label}
        </SegmentedControlItem>
      ))}
    </SegmentedControl>
  );
}

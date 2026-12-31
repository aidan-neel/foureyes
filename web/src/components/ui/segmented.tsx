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
      className={cx("relative isolate flex min-w-0 items-center", className)}
    >
      <SegmentedControlIndicator className="absolute top-(--segmented-control-indicator-top) left-(--segmented-control-indicator-left) -z-1 h-(--segmented-control-indicator-height) w-(--segmented-control-indicator-width) rounded-lg bg-active transition-[left,width] duration-200 ease-[cubic-bezier(0.2,0.8,0.2,1)] data-[activation-direction=none]:transition-none motion-reduce:transition-none max-md:rounded-full" />
      {options.map((option) => (
        <SegmentedControlItem
          key={option.value}
          value={option.value}
          className={cx(
            "h-7 rounded-lg px-2.5 text-body font-medium whitespace-nowrap text-dim transition-colors duration-100 hover:text-ink data-checked:text-ink max-md:h-11 max-md:rounded-full max-md:px-4 max-md:text-[15px]",
            fill && "flex-1",
          )}
        >
          {option.label}
        </SegmentedControlItem>
      ))}
    </SegmentedControl>
  );
}

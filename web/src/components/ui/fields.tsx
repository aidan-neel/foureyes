import { CaretUpDown, Check } from "@phosphor-icons/react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectItemIndicator,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@ui-sdk/react/select";
import {
  Slider,
  SliderControl,
  SliderIndicator,
  SliderThumb,
  SliderTrack,
  SliderValue,
} from "@ui-sdk/react/slider";
import { Switch, SwitchThumb } from "@ui-sdk/react/switch";
import { type ReactNode, useId } from "react";
import { cx } from "../../lib/cx";
import type { Option } from "./segmented";

const rowClass =
  "flex min-h-8 items-center justify-between gap-3 text-body text-dim touch:min-h-12 touch:text-[15px]";

export const panelClass = "rounded-lg bg-raised text-ink shadow-(--panel-shadow) outline-none";

interface SelectFieldProps<Value extends string> {
  readonly label: string;
  readonly options: readonly Option<Value>[];
  readonly value: Value;
  readonly onChange: (value: Value) => void;
}

export function SelectField<Value extends string>({
  label,
  options,
  value,
  onChange,
}: SelectFieldProps<Value>) {
  return (
    <Select
      items={options.map(({ value: id, label: text }) => ({ value: id, label: text }))}
      value={value}
      presentation="auto"
      onValueChange={(next: string | null) => {
        const picked = options.find((option) => option.value === next);
        if (picked) onChange(picked.value);
      }}
    >
      <div className={rowClass}>
        <SelectLabel>{label}</SelectLabel>
        <SelectTrigger className="-mr-2 flex h-7 min-w-0 items-center gap-1.5 rounded-lg px-2 font-medium text-ink transition-colors duration-100 hover:bg-field data-open:bg-field touch:h-11">
          <SelectValue className="truncate" />
          <CaretUpDown size={12} aria-hidden className="shrink-0 text-dim" />
        </SelectTrigger>
      </div>
      <SelectContent
        sideOffset={4}
        className={cx(
          panelClass,
          "max-h-(--available-height) min-w-(--anchor-width) overflow-y-auto p-1",
        )}
      >
        <p aria-hidden data-sheet-title className="hidden text-[17px] font-semibold">
          {label}
        </p>
        {options.map((option) => (
          <SelectItem
            key={option.value}
            value={option.value}
            label={option.label}
            className="flex h-8 items-center gap-6 rounded-lg px-2 text-body text-soft outline-none data-highlighted:bg-active data-highlighted:text-ink data-selected:text-ink"
          >
            <span className="min-w-0 flex-1 truncate">{option.label}</span>
            <SelectItemIndicator>
              <Check size={14} weight="bold" aria-hidden />
            </SelectItemIndicator>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

interface SwitchFieldProps {
  readonly label: string;
  readonly checked: boolean;
  readonly onChange: (checked: boolean) => void;
}

export function SwitchField({ label, checked, onChange }: SwitchFieldProps) {
  const id = useId();
  return (
    <label htmlFor={id} className={cx(rowClass, "cursor-pointer")}>
      {label}
      <Switch
        id={id}
        checked={checked}
        onCheckedChange={onChange}
        className="flex h-[18px] w-[30px] shrink-0 items-center rounded-full bg-active p-0.5 transition-colors duration-150 data-checked:bg-brand touch:h-7 touch:w-12"
      >
        <SwitchThumb className="size-3.5 rounded-full bg-white transition-[translate,background-color] duration-200 ease-[cubic-bezier(0.2,0.8,0.2,1)] data-checked:translate-x-3 motion-reduce:transition-none touch:size-6 touch:data-checked:translate-x-5" />
      </Switch>
    </label>
  );
}

interface SliderFieldProps {
  readonly label: string;
  readonly value: number;
  readonly min: number;
  readonly max: number;
  readonly step?: number;
  readonly format: (value: number) => string;
  readonly onChange: (value: number) => void;
}

export function SliderField({
  label,
  value,
  min,
  max,
  step = 1,
  format,
  onChange,
}: SliderFieldProps) {
  return (
    <Slider
      value={value}
      min={min}
      max={max}
      step={step}
      format={format}
      thumbAlignment="edge"
      onValueChange={(next: number) => onChange(next)}
      className="flex flex-col"
    >
      <span className="flex items-center justify-between text-body text-dim touch:text-[15px]">
        {label}
        <SliderValue className="font-medium text-ink tabular-nums" />
      </span>
      <SliderControl className="group flex h-7 items-center touch:h-11">
        <SliderTrack className="relative h-1 w-full rounded-full bg-active touch:h-1.5">
          <SliderIndicator className="h-full rounded-full bg-brand" />
          <SliderThumb
            aria-label={label}
            className="size-3.5 rounded-full bg-white shadow-[0_0_0_0.5px_rgb(0_0_0/0.3),0_1px_3px_rgb(0_0_0/0.35)] transition-[scale] duration-150 group-hover:scale-110 has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink data-dragging:scale-120 touch:size-6"
          />
        </SliderTrack>
      </SliderControl>
    </Slider>
  );
}

export function Row({ label, children }: { readonly label: string; readonly children: ReactNode }) {
  return (
    <div className={rowClass}>
      <span className="min-w-0 truncate">{label}</span>
      <span className="text-right font-medium text-ink tabular-nums">{children}</span>
    </div>
  );
}

export function Section({
  title,
  action,
  children,
}: {
  readonly title: string;
  readonly action?: ReactNode;
  readonly children: ReactNode;
}) {
  return (
    <section className="flex flex-col border-b border-line last:border-b-0">
      <div className="flex min-h-10 items-center justify-between gap-2 px-4 max-md:px-0 touch:min-h-12">
        <h2 className="text-body font-semibold text-ink max-md:text-[17px]">{title}</h2>
        {action}
      </div>
      <div className="flex flex-col gap-1 px-4 pb-4 max-md:px-0">{children}</div>
    </section>
  );
}

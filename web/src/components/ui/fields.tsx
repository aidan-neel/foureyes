import { CaretDown, Check } from "@phosphor-icons/react";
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
  "flex min-h-10 items-center justify-between gap-3 text-body text-ink touch:min-h-13 touch:text-[15px]";

export const panelClass = "rounded-[10px] bg-raised text-ink shadow-(--panel-shadow) outline-none";

interface SelectProps<Value extends string> {
  readonly label: string;
  readonly options: readonly Option<Value>[];
  readonly value: Value;
  readonly onChange: (value: Value) => void;
}

function Choices<Value extends string>({
  label,
  options,
  value,
  onChange,
  children,
}: SelectProps<Value> & { readonly children: ReactNode }) {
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
      {children}
      <SelectContent
        sideOffset={4}
        className={cx(
          panelClass,
          "max-h-(--available-height) min-w-[max(var(--anchor-width),160px)] overflow-y-auto p-1",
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
            className="flex h-7 items-center gap-6 rounded-md px-2 text-body text-ink outline-none data-highlighted:bg-active"
          >
            <span className="min-w-0 flex-1 truncate">{option.label}</span>
            <SelectItemIndicator>
              <Check size={13} weight="bold" aria-hidden />
            </SelectItemIndicator>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

/** A setting: its name on the left and a dropdown as wide as its choice on the right. */
export function SelectField<Value extends string>(props: SelectProps<Value>) {
  return (
    <Choices {...props}>
      <div className={rowClass}>
        <SelectLabel className="shrink-0">{props.label}</SelectLabel>
        <SelectTrigger className="cap flex h-7 min-w-0 items-center gap-1.5 rounded-md pr-2 pl-2.5 touch:h-11 touch:rounded-[10px] touch:px-3.5">
          <SelectValue className="truncate" />
          <CaretDown size={11} aria-hidden className="shrink-0 text-dim" />
        </SelectTrigger>
      </div>
    </Choices>
  );
}

/** The same choice as plain text, for a row of them inside a composer. */
export function InlineSelect<Value extends string>(props: SelectProps<Value>) {
  return (
    <Choices {...props}>
      <SelectTrigger
        aria-label={props.label}
        className="ghost flex h-7 min-w-0 items-center gap-1 rounded-md px-2 touch:h-11 touch:rounded-[10px] touch:text-[15px]"
      >
        <SelectValue className="truncate" />
        <CaretDown size={11} aria-hidden className="shrink-0" />
      </SelectTrigger>
    </Choices>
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
        <SwitchThumb className="size-3.5 rounded-full bg-white shadow-[0_1px_2px_rgb(0_0_0/0.4)] transition-[translate] duration-200 ease-[cubic-bezier(0.2,0.8,0.2,1)] data-checked:translate-x-3 motion-reduce:transition-none touch:size-6 touch:data-checked:translate-x-5" />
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
      className="flex flex-col pt-2"
    >
      <span className="flex items-center justify-between text-body text-ink touch:text-[15px]">
        {label}
        <SliderValue className="text-dim tabular-nums" />
      </span>
      <SliderControl className="group flex h-7 items-center touch:h-11">
        <SliderTrack className="relative h-1 w-full rounded-full bg-active touch:h-1.5">
          <SliderIndicator className="h-full rounded-full bg-ink" />
          <SliderThumb
            aria-label={label}
            className="size-3.5 rounded-full bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.18),0_1px_3px_rgb(0_0_0/0.45)] transition-[scale] duration-150 group-hover:scale-110 has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink data-dragging:scale-120 touch:size-6"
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
      <span className="text-right text-dim tabular-nums">{children}</span>
    </div>
  );
}

interface SectionProps {
  readonly title: string;
  readonly action?: ReactNode;
  readonly className?: string;
  readonly children: ReactNode;
}

/** A settings group: a small label over a card of rows, with a hairline between rows. */
export function Section({ title, action, className, children }: SectionProps) {
  return (
    <section className={cx("flex flex-col gap-1.5", className)}>
      <div className="flex h-6 items-center justify-between gap-2 px-1 touch:h-auto touch:min-h-8">
        <h2 className="text-small font-medium text-dim max-md:text-body">{title}</h2>
        {action}
      </div>
      <div className="card flex flex-col divide-y divide-line px-3 [--pad:12px] max-md:px-4 max-md:[--pad:16px]">
        {children}
      </div>
    </section>
  );
}

/** A framed block of results. */
export function Card({ title, action, className, children }: SectionProps) {
  return (
    <section className={cx("card flex min-w-0 flex-col gap-3 p-4 [--pad:16px]", className)}>
      <div className="flex min-h-7 flex-wrap items-center justify-between gap-x-4 gap-y-1">
        <h2 className="text-title font-medium text-ink max-md:text-[17px]">{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}

export function Stat({
  label,
  children,
}: {
  readonly label: string;
  readonly children: ReactNode;
}) {
  return (
    <div className="min-w-0">
      <dt className="truncate text-small text-dim">{label}</dt>
      <dd className="mt-0.5 truncate text-[16px] leading-[22px] font-medium text-ink tabular-nums">
        {children}
      </dd>
    </div>
  );
}

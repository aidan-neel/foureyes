import { Button, cn, Input } from "@neel-ui/react";
import { useEffect, useState } from "react";
import type { GalleryPatch } from "../../api/photoreal-schema";
import { cmToInches, formatCm, formatInches, formatMeasure, inchesToCm } from "../../lib/format";
import { PRINTED_SIDE_MAX_CM, PRINTED_SIDE_MIN_CM, PRINTED_SIZE_PRESETS_IN } from "./selection";

const MIN_IN = cmToInches(PRINTED_SIDE_MIN_CM);
const MAX_IN = cmToInches(PRINTED_SIDE_MAX_CM);

interface PrintSizeControlProps {
  readonly patch: GalleryPatch | null;
  readonly applies: boolean;
  readonly defaultSideCm: number;
  readonly printedSizeIn: number | null | undefined;
  readonly onChange: (value: number | null | undefined) => void;
}

export function PrintSizeControl({
  patch,
  applies,
  defaultSideCm,
  printedSizeIn,
  onChange,
}: PrintSizeControlProps) {
  const defaultIn = cmToInches(defaultSideCm);
  const [draft, setDraft] = useState(() => formatMeasure(printedSizeIn ?? defaultIn));

  useEffect(() => {
    if (printedSizeIn === null) setDraft(formatMeasure(defaultIn));
  }, [defaultIn, printedSizeIn]);

  const chosen = (value: number | null) => {
    onChange(value);
    setDraft(formatMeasure(value ?? defaultIn));
  };

  const commitDraft = (text: string) => {
    setDraft(text);
    const inches = Number(text.trim());
    const cm = inchesToCm(inches);
    onChange(
      text.trim() !== "" &&
        Number.isFinite(inches) &&
        cm >= PRINTED_SIDE_MIN_CM &&
        cm <= PRINTED_SIDE_MAX_CM
        ? inches
        : undefined,
    );
  };

  const shownCm =
    printedSizeIn === undefined
      ? null
      : printedSizeIn === null
        ? defaultSideCm
        : inchesToCm(printedSizeIn);
  const range = patch?.board_side_cm_range ?? null;
  const outsideRange =
    range !== null && shownCm !== null && (shownCm < range[0] || shownCm > range[1]);

  return (
    <section aria-labelledby="print-size-heading" className="flex flex-col gap-2">
      <div className="flex min-h-8 items-center justify-between gap-2">
        <h2 id="print-size-heading" className="text-fg-muted text-label">
          Printed size
        </h2>
        {shownCm !== null ? (
          <span className="font-mono text-fg-muted text-meta tabular-nums">
            {formatInches(cmToInches(shownCm))} · {formatCm(shownCm)}
          </span>
        ) : null}
      </div>
      {!applies ? (
        <p className="text-fg-muted text-meta">
          Shirt-print patches follow the torso, so printed size only applies to poster and banner
          patches.
        </p>
      ) : null}
      <fieldset className="m-0 flex min-w-0 flex-wrap gap-1.5 border-0 p-0">
        <legend className="sr-only">Preset board sizes</legend>
        {PRINTED_SIZE_PRESETS_IN.map((preset) => {
          const active = printedSizeIn === preset;
          return (
            <button
              key={preset}
              type="button"
              disabled={!applies}
              aria-pressed={active}
              aria-label={`${preset} inches`}
              onClick={() => chosen(active ? null : preset)}
              className={cn(
                "min-h-7 rounded-md bg-panel px-2.5 text-label tabular-nums outline-none",
                "focus-visible:ring-2 focus-visible:ring-primary disabled:opacity-40",
                active && "bg-raised shadow-[inset_0_0_0_1px_var(--color-primary)]",
              )}
            >
              {preset} in
            </button>
          );
        })}
      </fieldset>
      <div className="flex items-center gap-2">
        <label htmlFor="custom-print-size" className="text-fg-muted text-meta">
          Custom
        </label>
        <Input
          id="custom-print-size"
          size="sm"
          type="number"
          inputMode="decimal"
          step="any"
          min={MIN_IN}
          max={MAX_IN}
          disabled={!applies}
          invalid={printedSizeIn === undefined}
          value={draft}
          onChange={(event) => commitDraft(event.target.value)}
          className="w-28"
          trailing={<span className="text-fg-muted">in</span>}
          aria-describedby="print-size-help"
        />
        {printedSizeIn !== null && applies ? (
          <Button variant="ghost" size="sm" onClick={() => chosen(null)}>
            Use patch size ({formatInches(defaultIn)})
          </Button>
        ) : null}
      </div>
      <p id="print-size-help" className="text-fg-faint text-meta">
        {applies
          ? `${PRINTED_SIDE_MIN_CM}–${PRINTED_SIDE_MAX_CM} cm. Omit a choice to print at the patch's own size.`
          : "This patch renders at the size printed on the shirt."}
      </p>
      {range ? (
        <p className="text-fg-muted text-meta">
          Trained at {formatCm(range[0])}–{formatCm(range[1])} ({formatInches(cmToInches(range[0]))}
          –{formatInches(cmToInches(range[1]))}).
        </p>
      ) : null}
      {outsideRange ? (
        <p className="text-fg-muted text-meta">
          Outside the trained range, so treat this render as exploratory.
        </p>
      ) : null}
      {printedSizeIn === undefined ? (
        <p role="alert" className="text-danger text-meta">
          Enter a size between {formatInches(MIN_IN)} and {formatInches(MAX_IN)} (
          {PRINTED_SIDE_MIN_CM}–{PRINTED_SIDE_MAX_CM} cm).
        </p>
      ) : null}
    </section>
  );
}

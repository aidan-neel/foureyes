import { X } from "@phosphor-icons/react";
import {
  Dialog,
  DialogBackdrop,
  DialogClose,
  DialogContent,
  DialogTitle,
} from "@ui-sdk/react/dialog";
import { type CSSProperties, type ReactNode, useState } from "react";
import type { ModelResult, RenderResponse } from "../../api/photoreal-schema";
import { cx } from "../../lib/cx";
import { Scene, type Side } from "./scene";

const SIDE_NAMES: Record<Side, string> = { clean: "Clean", patched: "Patched" };

interface FitProps {
  readonly width: number;
  readonly height: number;
  readonly className?: string;
  readonly children: ReactNode;
}

/** The largest box with the picture's shape that its container can hold. */
export function Fit({ width, height, className, children }: FitProps) {
  return (
    <div className="@container-size grid min-h-0 min-w-0 flex-1 place-items-center">
      <div
        style={{ "--ratio": width / height } as CSSProperties}
        className={cx(
          "relative aspect-(--ratio) w-[min(100cqw,calc(100cqh*var(--ratio)))] overflow-hidden bg-stage",
          className,
        )}
      >
        {children}
      </div>
    </div>
  );
}

interface PairProps {
  readonly result: RenderResponse;
  readonly model: ModelResult | null;
}

export function Pair({ result, model }: PairProps) {
  const [zoomed, setZoomed] = useState<Side | null>(null);
  return (
    <div className="fade-in flex min-h-0 flex-1 gap-4">
      {(["clean", "patched"] as const).map((side) => (
        <figure key={side} className="flex min-w-0 flex-1 flex-col gap-2">
          <Fit width={result.width} height={result.height} className="rounded-[10px]">
            <button
              type="button"
              aria-label={`Zoom ${SIDE_NAMES[side].toLowerCase()} picture`}
              onClick={() => setZoomed(side)}
              className="absolute inset-0 cursor-zoom-in"
            >
              <Scene result={result} model={model} side={side} />
            </button>
          </Fit>
          <figcaption className="text-center text-dim">{SIDE_NAMES[side]}</figcaption>
        </figure>
      ))}
      <Dialog open={zoomed !== null} onOpenChange={(open) => !open && setZoomed(null)}>
        <DialogBackdrop />
        <DialogContent
          initialFocus="content"
          className="fixed inset-4 m-auto flex h-auto max-h-none w-auto max-w-none flex-col gap-3 rounded-xl bg-shell p-4 text-ink outline-none"
        >
          <div className="flex h-8 shrink-0 items-center justify-between">
            <DialogTitle className="text-title font-semibold">
              {zoomed ? SIDE_NAMES[zoomed] : ""}
            </DialogTitle>
            <DialogClose
              aria-label="Close"
              className="grid size-8 place-items-center rounded-lg text-dim transition-colors duration-100 hover:bg-field hover:text-ink"
            >
              <X size={14} weight="bold" aria-hidden />
            </DialogClose>
          </div>
          {zoomed ? (
            <Fit width={result.width} height={result.height} className="rounded-lg">
              <Scene result={result} model={model} side={zoomed} />
            </Fit>
          ) : null}
        </DialogContent>
      </Dialog>
    </div>
  );
}

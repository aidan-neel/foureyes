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
  /** Any CSS length. The picture is as wide as its place until it reaches this height. */
  readonly maxHeight: string;
  readonly className?: string;
  readonly caption?: string;
  readonly children: ReactNode;
}

export function Fit({ width, height, maxHeight, className, caption, children }: FitProps) {
  const style = { "--ratio": width / height, "--max": maxHeight } as CSSProperties;
  return (
    <div className="@container flex min-w-0 flex-1 flex-col items-center">
      <div style={style} className="w-[min(100cqw,calc(var(--max)*var(--ratio)))]">
        <div className={cx("relative aspect-(--ratio) overflow-hidden bg-stage", className)}>
          {children}
        </div>
        {caption ? <p className="mt-1.5 text-center font-medium text-soft">{caption}</p> : null}
      </div>
    </div>
  );
}

interface PairProps {
  readonly result: RenderResponse;
  readonly model: ModelResult | null;
  readonly maxHeight: string;
}

export function Pair({ result, model, maxHeight }: PairProps) {
  const [zoomed, setZoomed] = useState<Side | null>(null);
  return (
    <div className="flex min-w-0 flex-1 gap-3">
      {(["clean", "patched"] as const).map((side) => (
        <Fit
          key={side}
          width={result.width}
          height={result.height}
          maxHeight={maxHeight}
          caption={SIDE_NAMES[side]}
          {...(side === "clean" ? { className: "photo-morph" } : {})}
        >
          <button
            type="button"
            aria-label={`Zoom ${SIDE_NAMES[side].toLowerCase()} picture`}
            onClick={() => setZoomed(side)}
            className="absolute inset-0 cursor-zoom-in"
          >
            <Scene result={result} model={model} side={side} />
          </button>
        </Fit>
      ))}
      <Dialog open={zoomed !== null} onOpenChange={(open) => !open && setZoomed(null)}>
        <DialogBackdrop />
        <DialogContent
          initialFocus="content"
          className="fixed inset-4 m-auto flex h-auto max-h-none w-auto max-w-none flex-col gap-3 rounded-xl bg-canvas p-4 text-ink outline-none"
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
            <Fit
              width={result.width}
              height={result.height}
              maxHeight="calc(100dvh - 108px)"
              className="rounded-lg"
            >
              <Scene result={result} model={model} side={zoomed} />
            </Fit>
          ) : null}
        </DialogContent>
      </Dialog>
    </div>
  );
}

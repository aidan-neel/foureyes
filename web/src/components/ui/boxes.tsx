import type { CSSProperties, ReactNode } from "react";
import { cx } from "../../lib/cx";

export interface Rect {
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
}

export interface FrameSize {
  readonly width: number;
  readonly height: number;
}

const percent = (value: number, whole: number) => `${(100 * value) / whole}%`;

export const boxStyle = (box: Rect, size: FrameSize): CSSProperties => ({
  left: percent(box.x1, size.width),
  top: percent(box.y1, size.height),
  width: percent(box.x2 - box.x1, size.width),
  height: percent(box.y2 - box.y1, size.height),
});

export const boxClass = {
  seen: "absolute rounded-md shadow-[inset_0_0_0_1.5px_#fff,0_0_0_0.5px_rgb(0_0_0/0.45)]",
  patch: "absolute rounded-md shadow-[inset_0_0_0_2px_var(--patch),0_0_0_0.5px_rgb(0_0_0/0.45)]",
  back: "absolute rounded-md shadow-[inset_0_0_0_2px_#34d399,0_0_0_0.5px_rgb(0_0_0/0.45)]",
  hidden: "absolute rounded-md border-[1.5px] border-dashed border-white/80",
} as const;

const tagClass = {
  seen: "bg-white text-[#171717]",
  patch: "bg-patch text-black",
  back: "bg-[#34d399] text-black",
  hidden: "bg-black/70 text-white",
} as const;

interface TagProps {
  readonly tone: keyof typeof tagClass;
  readonly box: Rect;
  readonly size: FrameSize;
  readonly score?: number;
  readonly low?: boolean;
  readonly children: ReactNode;
}

const EDGE = 0.07;

/** Sits outside its box, so it covers neither a face nor the patch, unless the picture ends there. */
function tagSpot({ x1, y1, y2 }: Rect, { width, height }: FrameSize, low: boolean) {
  const side = x1 / width > 0.8 ? "right-0" : "left-0";
  if (low) return cx(side, y2 / height > 1 - EDGE ? "bottom-1 mx-1" : "top-full mt-1");
  return cx(side, y1 / height < EDGE ? "top-1 mx-1" : "bottom-full mb-1");
}

export function Tag({ tone, box, size, score, low = false, children }: TagProps) {
  return (
    <span
      className={cx(
        "absolute flex h-5 items-center gap-1.5 rounded px-1.5 text-small font-medium whitespace-nowrap",
        tagSpot(box, size, low),
        tagClass[tone],
      )}
    >
      {children}
      {score === undefined ? null : (
        <span className="tabular-nums opacity-65">{Math.round(score * 100)}%</span>
      )}
    </span>
  );
}

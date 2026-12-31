import { type CSSProperties, createContext, use, useRef } from "react";
import { classColor } from "../../lib/class-color";
import { cx } from "../../lib/cx";
import { useSize } from "../../lib/use-size";
import { placeTags, WHOLE } from "./tag-layout";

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

/** The part of the picture that a comparison leaves in view, so that labels stay inside it. */
export const ShownSpan = createContext(WHOLE);

const percent = (value: number, whole: number) => `${(100 * value) / whole}%`;

export const boxStyle = (box: Rect, size: FrameSize): CSSProperties => ({
  left: percent(box.x1, size.width),
  top: percent(box.y1, size.height),
  width: percent(box.x2 - box.x1, size.width),
  height: percent(box.y2 - box.y1, size.height),
});

/** What YOLO sees wears its class color. Orange is the patch, green is what Foureyes brought back. */
const boxClass = {
  seen: "shadow-[inset_0_0_0_2px_var(--class),0_0_0_1px_rgb(0_0_0/0.35)]",
  patch: "shadow-[inset_0_0_0_2px_var(--patch),0_0_0_1px_rgb(0_0_0/0.35)]",
  back: "shadow-[inset_0_0_0_2px_#2bc48a,0_0_0_1px_rgb(0_0_0/0.35)]",
  hidden: "border-[1.5px] border-dashed border-white/80",
} as const;

const tagClass = {
  seen: "bg-(--class) text-black",
  patch: "bg-patch text-black",
  back: "bg-[#2bc48a] text-black",
  hidden: "bg-black/70 text-white",
} as const;

const classStyle = (label = "") => ({ "--class": classColor(label) }) as CSSProperties;

export type BoxTone = keyof typeof boxClass;

export interface Boxed {
  readonly key: string;
  readonly box: Rect;
  readonly tone: BoxTone;
  readonly label?: string | undefined;
  readonly score?: number | undefined;
  readonly action?: { readonly label: string; readonly run: () => void } | undefined;
}

interface BoxesProps {
  readonly size: FrameSize;
  readonly items: readonly Boxed[];
  /** The time a box takes to reach its place in the next frame. */
  readonly glideMs?: number;
}

/** Boxes over a picture, with their labels in one layer on top so that no box hides a label. */
export function Boxes({ size, items, glideMs = 0 }: BoxesProps) {
  const layer = useRef<HTMLDivElement>(null);
  const tags = placeTags(items, size, useSize(layer), use(ShownSpan));

  return (
    <div
      ref={layer}
      className="pointer-events-none absolute inset-0 overflow-hidden"
      style={{ "--glide": `${glideMs}ms` } as CSSProperties}
    >
      {items.map(({ key, box, tone, label, action }) => {
        const className = cx("box-in glide absolute rounded-[3px]", boxClass[tone]);
        const style = { ...boxStyle(box, size), ...classStyle(label) };
        if (!action) return <div key={key} style={style} className={className} />;
        return (
          <button
            key={key}
            type="button"
            aria-label={action.label}
            onClick={action.run}
            style={style}
            className={cx(className, "pointer-events-auto hover:bg-white/10 active:bg-white/20")}
          />
        );
      })}
      {items.map(({ key, tone, label, score }) => {
        const spot = tags.get(key);
        if (!spot) return null;
        return (
          <span
            key={key}
            style={{ left: spot.left, top: spot.top, ...classStyle(label) }}
            className={cx(
              "fade-in glide absolute flex h-5 items-center gap-1.5 rounded-[3px] px-1.5 text-small font-semibold whitespace-nowrap",
              tagClass[tone],
            )}
          >
            {label}
            {score === undefined ? null : (
              <span className="tabular-nums opacity-75">{Math.round(score * 100)}%</span>
            )}
          </span>
        );
      })}
    </div>
  );
}

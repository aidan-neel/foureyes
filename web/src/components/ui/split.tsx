import { CaretLeft, CaretRight } from "@phosphor-icons/react";
import { type ReactNode, useState } from "react";
import { ShownSpan } from "./boxes";

interface SplitProps {
  readonly left: ReactNode;
  readonly right: ReactNode;
  readonly leftName: string;
}

/** Two pictures of the same size with a divider between them. */
export function Split({ left, right, leftName }: SplitProps) {
  const [position, setPosition] = useState(50);

  return (
    <div className="absolute inset-0 select-none">
      <div className="absolute inset-0">
        <ShownSpan value={{ from: position / 100, to: 1 }}>{right}</ShownSpan>
      </div>
      <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
        <ShownSpan value={{ from: 0, to: position / 100 }}>{left}</ShownSpan>
      </div>
      <input
        type="range"
        aria-label="Compare"
        aria-valuetext={`${Math.round(position)}% ${leftName}`}
        min={0}
        max={100}
        step={0.1}
        value={position}
        onKeyDown={(event) => {
          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
          event.preventDefault();
          const step = event.key === "ArrowLeft" ? -2 : 2;
          setPosition((current) => Math.max(0, Math.min(100, current + step)));
        }}
        onChange={(event) => setPosition(event.currentTarget.valueAsNumber)}
        className="peer absolute inset-0 m-0 size-full cursor-ew-resize touch-pan-y opacity-0"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_3px_rgb(0_0_0/0.5)]"
        style={{ left: `${position}%` }}
      />
      <span
        aria-hidden="true"
        className="pointer-events-none absolute top-1/2 flex h-8 w-9 -translate-1/2 items-center justify-center rounded-full bg-white text-black transition-[scale] duration-150 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-white peer-active:scale-110 touch:h-11 touch:w-12"
        style={{ left: `clamp(24px, ${position}%, 100% - 24px)` }}
      >
        <CaretLeft size={12} weight="bold" />
        <CaretRight size={12} weight="bold" />
      </span>
    </div>
  );
}

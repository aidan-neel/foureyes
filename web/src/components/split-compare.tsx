import { ArrowLeftRight, Maximize } from "@mynaui/icons-react";
import { SegmentedControl } from "@neel-ui/react";
import { useState } from "react";
import type { LiveFrameResponse } from "../api/schema";
import { FILL_LABELS, HEATMAP_STYLE_LABELS } from "./live-defense-parts";
import { ZoomImage } from "./media";

const VIEWS = [
  { value: "split", label: "Split Compare" },
  { value: "grid", label: "3-Up Grid" },
] as const;

const LAYERS = [
  { value: "after", label: "Defended", ariaLabel: "Mitigated + YOLO after" },
  { value: "heatmap", label: "Heatmap", ariaLabel: "Optical Heatmap" },
] as const;

interface Pane {
  readonly title: string;
  readonly src: string;
}

const CAPTION =
  "absolute top-3 rounded-full bg-black/60 px-2.5 py-1 font-medium text-meta text-white backdrop-blur-sm";

function SplitCompare({
  before,
  right,
  label,
}: {
  readonly before: Pane;
  readonly right: Pane;
  readonly label: string;
}) {
  const [position, setPosition] = useState(50);
  const [wide, setWide] = useState(true);

  return (
    <div
      className={`relative isolate w-full select-none overflow-hidden rounded-card bg-chrome ${wide ? "aspect-video" : "aspect-[4/3]"}`}
    >
      <img
        src={right.src}
        alt={right.title}
        draggable={false}
        className="absolute inset-0 size-full object-contain"
      />
      <img
        src={before.src}
        alt={before.title}
        draggable={false}
        className="absolute inset-0 size-full bg-chrome object-contain"
        onLoad={({ currentTarget }) =>
          setWide(currentTarget.naturalWidth / currentTarget.naturalHeight > 1.55)
        }
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      />
      {position > 22 && <span className={`${CAPTION} left-3`}>Before</span>}
      {position < 72 && <span className={`${CAPTION} right-3`}>{label}</span>}
      <input
        type="range"
        aria-label="Before and after divider"
        aria-valuetext={`${position}% before, ${Number((100 - position).toFixed(1))}% ${label}`}
        min={0}
        max={100}
        step={0.1}
        value={position}
        onKeyDown={(event) => {
          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
          event.preventDefault();
          const step = event.key === "ArrowLeft" ? -1 : 1;
          setPosition(Math.max(0, Math.min(100, Math.round(position) + step)));
        }}
        onChange={(event) => setPosition(event.currentTarget.valueAsNumber)}
        className="peer absolute inset-0 m-0 size-full cursor-ew-resize touch-pan-y opacity-0"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_5px_#0006]"
        style={{ left: `${position}%` }}
      />
      <span
        aria-hidden="true"
        className="pointer-events-none absolute top-1/2 grid size-9 -translate-1/2 place-items-center rounded-full bg-white text-neutral-900 shadow-md peer-focus-visible:ring-4 peer-focus-visible:ring-primary peer-active:scale-110 motion-safe:transition-transform"
        style={{ left: `clamp(1.5rem, ${position}%, 100% - 1.5rem)` }}
      >
        <ArrowLeftRight className="size-5" />
      </span>
    </div>
  );
}

export function DefenseViewer({ frame }: { readonly frame: LiveFrameResponse | null }) {
  const [view, setView] = useState<"split" | "grid">("split");
  const [layer, setLayer] = useState<"after" | "heatmap">("after");
  const split = view === "split";
  if (!frame) return null;
  const panes = {
    before: { title: "Input + YOLO before", src: frame.before_jpeg_b64 },
    heatmap: {
      title: frame.heatmap_style
        ? `Optical Heatmap · ${HEATMAP_STYLE_LABELS[frame.heatmap_style]}`
        : "Optical Heatmap",
      src: frame.heatmap_jpeg_b64,
    },
    after: {
      title: `Mitigated (${FILL_LABELS[frame.fill]}) + YOLO after`,
      src: frame.after_jpeg_b64,
    },
  };

  return (
    <section aria-label="Frame comparison" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <SegmentedControl
          aria-label="View mode"
          options={VIEWS}
          value={view}
          onValueChange={setView}
        />
        {split && (
          <SegmentedControl
            aria-label="Right image"
            className="rounded-full [&_[role=radio]]:rounded-full"
            options={LAYERS}
            value={layer}
            onValueChange={setLayer}
          />
        )}
      </div>
      {split && (
        <SplitCompare
          before={panes.before}
          right={panes[layer]}
          label={layer === "after" ? "Defended" : "Heatmap"}
        />
      )}
      <div className={split ? "grid grid-cols-3 gap-2 sm:gap-4" : "grid gap-4 md:grid-cols-3"}>
        {Object.entries(panes).map(([key, pane]) => (
          <div key={key} className="relative min-w-0">
            <ZoomImage
              {...pane}
              aspect={split ? "aspect-video sm:w-24 sm:shrink-0" : "aspect-[4/3]"}
              className={split ? "sm:flex-row sm:items-center sm:gap-3" : undefined}
            />
            {split && (
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-1 left-1 rounded-md bg-black/60 p-1 text-white"
              >
                <Maximize className="size-3.5" />
              </span>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}

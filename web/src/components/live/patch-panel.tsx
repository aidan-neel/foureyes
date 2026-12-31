import {
  Slider,
  SliderControl,
  SliderIndicator,
  SliderThumb,
  SliderTrack,
  SliderValue,
} from "@ui-sdk/react/slider";
import type { GalleryPatch } from "../../api/photoreal-schema";
import { PatchField } from "../patches/patch-field";
import { Section, SliderField } from "../ui/fields";
import type { LivePatch, Placement } from "./geometry";

export const PATCH_SCALE = { min: 0.3, max: 1.2, start: 0.8 } as const;

const asPercent = (value: number) => `${Math.round(value * 100)}%`;

interface PatchPanelProps {
  readonly patches: readonly GalleryPatch[];
  readonly patch: LivePatch | null;
  readonly placement: Placement | null;
  readonly scale: number;
  readonly onScale: (scale: number) => void;
  readonly onPick: (patch: GalleryPatch) => void;
  readonly onUpload: (file: File) => void;
  readonly onRemove: () => void;
}

function PatchSize({ scale, onScale }: Pick<PatchPanelProps, "scale" | "onScale">) {
  return (
    <SliderField
      label="Size"
      value={scale}
      min={PATCH_SCALE.min}
      max={PATCH_SCALE.max}
      step={0.05}
      format={asPercent}
      onChange={onScale}
    />
  );
}

/** The same slider, laid over the picture so that the picture keeps its size. */
export function PatchSizeBar({ scale, onScale }: Pick<PatchPanelProps, "scale" | "onScale">) {
  return (
    <Slider
      value={scale}
      min={PATCH_SCALE.min}
      max={PATCH_SCALE.max}
      step={0.05}
      format={asPercent}
      thumbAlignment="edge"
      onValueChange={(next: number) => onScale(next)}
      className="fade-in absolute inset-x-4 bottom-4 flex h-11 items-center gap-3 rounded-full border border-edge bg-raised px-5 text-ink shadow-(--panel-shadow)"
    >
      <SliderControl className="flex h-11 min-w-0 flex-1 items-center">
        <SliderTrack className="relative h-1.5 w-full rounded-full bg-active">
          <SliderIndicator className="h-full rounded-full bg-ink" />
          <SliderThumb
            aria-label="Patch size"
            className="size-6 rounded-full bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.18),0_1px_3px_rgb(0_0_0/0.45)] has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink"
          />
        </SliderTrack>
      </SliderControl>
      <SliderValue className="w-11 text-right text-[15px] font-medium tabular-nums" />
    </Slider>
  );
}

export function PatchPanel({
  patches,
  patch,
  placement,
  scale,
  onScale,
  onPick,
  onUpload,
  onRemove,
}: PatchPanelProps) {
  return (
    <Section
      title="Patch"
      action={
        placement ? (
          <button
            type="button"
            onClick={onRemove}
            className="ghost fade-in rounded-md px-1.5 text-small touch:h-9 touch:px-3 touch:text-body"
          >
            Remove
          </button>
        ) : null
      }
    >
      <PatchField
        patches={patches}
        selected={patch?.id ?? null}
        name={patch?.name ?? "Choose"}
        detail={placement ? `On ${placement.target.class_name}` : "Tap a detection"}
        thumb={patch?.thumb ?? null}
        onPick={onPick}
        onUpload={onUpload}
      />
      <PatchSize scale={scale} onScale={onScale} />
    </Section>
  );
}

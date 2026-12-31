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

export function PatchSize({ scale, onScale }: Pick<PatchPanelProps, "scale" | "onScale">) {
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
            className="fade-in -mr-2 h-7 rounded-lg px-2 font-medium text-dim transition-colors duration-100 hover:bg-field hover:text-ink"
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

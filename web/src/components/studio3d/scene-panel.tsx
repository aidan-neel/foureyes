import { CaretRight } from "@phosphor-icons/react";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import type { GalleryPatch } from "../../api/photoreal-schema";
import type { StudioCatalog } from "../../api/studio3d-schema";
import { CM_PER_INCH } from "../../lib/format";
import { patchName } from "../../lib/patch-name";
import { PatchField } from "../patches/patch-field";
import { Section, SelectField, SliderField, SwitchField } from "../ui/fields";
import { Segmented } from "../ui/segmented";
import { type ChangeScene, lightingOf, mountOf, type SceneSettings, worldOf } from "./presets";
import type { PathTrace } from "./use-path-trace";
import { SAMPLES } from "./use-path-trace";
import type { Vision } from "./use-vision";
import { VisionResults } from "./vision-overlay";

const SURFACES = [
  { value: "printed", label: "Printed" },
  { value: "raw", label: "Raw" },
  { value: "gray_control", label: "Gray" },
] as const;

const QUALITY = [
  { value: "fast", label: "Fast" },
  { value: "balanced", label: "Balanced" },
  { value: "ultra", label: "Ultra" },
] as const;

interface NumberSetting {
  readonly label: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly unit: string;
  /** Scene units in one shown unit. */
  readonly per?: number;
}

const NUMBERS = {
  sunElevationDeg: { label: "Sun height", min: 2, max: 88, step: 1, unit: "°" },
  sunAzimuthDeg: { label: "Sun direction", min: -180, max: 180, step: 1, unit: "°" },
  kelvin: { label: "Warmth", min: 2200, max: 10000, step: 100, unit: " K" },
  exposure: { label: "Exposure", min: 0.15, max: 2.4, step: 0.05, unit: "×" },
  physicalSideCm: { label: "Size", min: 8, max: 40, step: 1, unit: " in", per: CM_PER_INCH },
  bowCm: { label: "Bend", min: 0, max: 2, step: 0.1, unit: " in", per: CM_PER_INCH },
  tiltDeg: { label: "Tilt", min: -10, max: 20, step: 1, unit: "°" },
} as const satisfies Record<string, NumberSetting>;

const LIGHT_NUMBERS = ["sunElevationDeg", "sunAzimuthDeg", "kelvin", "exposure"] as const;
const POSTER_NUMBERS = ["physicalSideCm", "bowCm", "tiltDeg"] as const;

interface ScenePanelProps {
  readonly catalog: StudioCatalog;
  readonly patches: readonly GalleryPatch[];
  readonly patch: GalleryPatch | null;
  readonly onPatch: (patch: GalleryPatch) => void;
  readonly scene: SceneSettings;
  readonly onChange: ChangeScene;
  readonly vision: Vision;
  readonly shown: string;
  readonly onShow: (model: string) => void;
  readonly heatmap: number;
  readonly onHeatmap: (opacity: number) => void;
  readonly trace: PathTrace;
}

export function ScenePanel({
  catalog,
  patches,
  patch,
  onPatch,
  scene,
  onChange,
  vision,
  shown,
  onShow,
  heatmap,
  onHeatmap,
  trace,
}: ScenePanelProps) {
  const number = (key: keyof typeof NUMBERS) => {
    const { label, min, max, step, unit, per = 1 }: NumberSetting = NUMBERS[key];
    const decimals = String(step).split(".")[1]?.length ?? 0;
    return (
      <SliderField
        key={key}
        label={label}
        min={min}
        max={max}
        step={step}
        value={scene[key] / per}
        format={(value) => `${Number(value.toFixed(decimals))}${unit}`}
        onChange={(value) => onChange({ [key]: value * per })}
      />
    );
  };

  return (
    <>
      <Section title="Poster">
        <PatchField
          patches={patches}
          selected={patch?.id ?? null}
          name={patch ? patchName(patch.name) : "Choose"}
          detail={patch?.objective === "fpi" ? "Fake people" : "Hide people"}
          thumb={patch?.thumb_url ?? null}
          onPick={onPatch}
        />
        <Segmented
          label="Surface"
          fill
          options={SURFACES}
          value={scene.surfaceMode}
          onChange={(surfaceMode) => onChange({ surfaceMode })}
          className="py-1.5"
        />
        {POSTER_NUMBERS.map(number)}
      </Section>
      <Section title="Scene">
        <SelectField
          label="Place"
          options={catalog.worlds.map(({ id, label }) => ({
            value: id,
            label: label.replace(" · ", ", "),
          }))}
          value={scene.worldId}
          onChange={(id) => {
            const next = catalog.worlds.find((world) => world.id === id);
            if (next) onChange(worldOf(next, catalog));
          }}
        />
        <SelectField
          label="Mount"
          options={catalog.mounts.map(({ id, label }) => ({ value: id, label }))}
          value={scene.mountId}
          onChange={(id) => {
            const next = catalog.mounts.find((mount) => mount.id === id);
            if (next) onChange(mountOf(next));
          }}
        />
        <SelectField
          label="Light"
          options={catalog.lighting.map(({ id, label }) => ({ value: id, label }))}
          value={scene.lightingId}
          onChange={(id) => {
            const next = catalog.lighting.find((light) => light.id === id);
            if (next) onChange(lightingOf(next));
          }}
        />
        <Collapsible>
          <CollapsibleTrigger className="group flex h-10 w-full items-center justify-between text-ink touch:h-13 touch:text-[15px]">
            Adjust light
            <CaretRight
              size={12}
              aria-hidden
              className="text-dim transition-[rotate] duration-200 group-data-open:rotate-90"
            />
          </CollapsibleTrigger>
          <CollapsiblePanel>
            <div className="divide-y divide-line border-t border-line">
              {LIGHT_NUMBERS.map(number)}
            </div>
          </CollapsiblePanel>
        </Collapsible>
      </Section>
      <Section title="Detection">
        <VisionResults vision={vision} models={catalog.eval_models} shown={shown} onShow={onShow} />
        <SwitchField label="Find patches" checked={vision.defense} onChange={vision.setDefense} />
        {vision.defense ? (
          <SliderField
            label="Heatmap"
            value={heatmap}
            min={0}
            max={1}
            step={0.05}
            format={(value) => `${Math.round(value * 100)}%`}
            onChange={onHeatmap}
          />
        ) : null}
      </Section>
      <Section title="Quality">
        <SelectField
          label="Preview"
          options={QUALITY}
          value={scene.quality}
          onChange={(quality) => onChange({ quality })}
        />
        <SelectField
          label="Path trace"
          options={SAMPLES}
          value={trace.samples}
          onChange={trace.setSamples}
        />
      </Section>
    </>
  );
}

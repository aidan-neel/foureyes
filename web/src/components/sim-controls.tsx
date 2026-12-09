import { Play } from "@mynaui/icons-react";
import { Button, Field, NumberField, SegmentedControl, Select } from "@neel-ui/react";
import { useId } from "react";
import {
  DUST2_CHARACTERS,
  type Dust2Character,
  LIGHTINGS,
  type Lighting,
  type Patch,
  POSTER_MOUNTS,
  type PosterMount,
  SIM_MODELS,
  type SimModel,
  STAGINGS,
  type Staging,
  SURFACE_TYPES,
  type SurfaceType,
  WORLD_SCENES,
  type WorldScene,
} from "../api/schema";
import {
  BACKEND_LABELS,
  CHARACTER_LABELS,
  humanize,
  isDust2World,
  LIGHTING_LABELS,
  MODE_LABELS,
  MODEL_LABELS,
  MOUNT_LABELS,
  STAGING_LABELS,
  SURFACE_LABELS,
  shortSuite,
  WORLD_LABELS,
} from "../lib/format";

export interface SimSettings {
  readonly worldScene: WorldScene;
  readonly staging: Staging;
  readonly mount: PosterMount;
  readonly character: Dust2Character;
  readonly surfaceType: SurfaceType;
  readonly lighting: Lighting;
  readonly distanceM: number;
  readonly azimuthDeg: number;
  readonly elevationDeg: number;
  readonly model: SimModel;
  readonly spp: Spp;
  readonly seed: number;
}

const SPPS = ["4", "8", "16"] as const;
type Spp = (typeof SPPS)[number];

export const DEFAULT_SIM_SETTINGS: SimSettings = {
  worldScene: "dust2_a_site",
  staging: "agent",
  mount: "easel_flat",
  character: "t_phoenix",
  surfaceType: "cloth_fold",
  lighting: "sunny_direct",
  distanceM: 3.4,
  azimuthDeg: 0,
  elevationDeg: 5,
  model: "yolo11n.pt",
  spp: "8",
  seed: 1337,
};

const WORLD_OPTIONS = WORLD_SCENES.map((value) => ({ value, label: WORLD_LABELS[value] }));
const POSTER_WORLD_OPTIONS = WORLD_OPTIONS.filter((option) => isDust2World(option.value));
const STAGING_OPTIONS = STAGINGS.map((value) => ({ value, label: STAGING_LABELS[value] }));
const MOUNT_OPTIONS = POSTER_MOUNTS.map((value) => ({ value, label: MOUNT_LABELS[value] }));
const CHARACTER_OPTIONS = DUST2_CHARACTERS.map((value) => ({
  value,
  label: CHARACTER_LABELS[value],
}));
const SURFACE_OPTIONS = SURFACE_TYPES.map((value) => ({ value, label: SURFACE_LABELS[value] }));
const LIGHTING_OPTIONS = LIGHTINGS.map((value) => ({ value, label: LIGHTING_LABELS[value] }));
const MODEL_OPTIONS = SIM_MODELS.map((value) => ({ value, label: MODEL_LABELS[value] }));
const SPP_OPTIONS = SPPS.map((value) => ({ value, label: value }));

interface RangeProps {
  readonly label: string;
  readonly value: number;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly format: (value: number) => string;
  readonly onChange: (value: number) => void;
  readonly disabled: boolean;
}

function Range({ label, value, min, max, step, format, onChange, disabled }: RangeProps) {
  const id = useId();

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="font-medium text-fg-secondary text-label">
          {label}
        </label>
        <output htmlFor={id} className="font-mono text-fg-muted text-meta tabular-nums">
          {format(value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-valuetext={format(value)}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
        className="h-4 w-full cursor-pointer accent-primary disabled:cursor-not-allowed disabled:opacity-50"
      />
    </div>
  );
}

const signedDeg = (value: number) => `${value > 0 ? "+" : ""}${value}°`;

const patchOption = (patch: Patch) => ({
  value: patch.id,
  label: `${humanize(patch.preset)} · ${MODE_LABELS[patch.mode]} · ${BACKEND_LABELS[patch.backend]} · ${shortSuite(patch.suite_label)}`,
});

export function withStaging(settings: SimSettings, staging: Staging): SimSettings {
  const worldScene =
    staging === "poster" && !isDust2World(settings.worldScene)
      ? DEFAULT_SIM_SETTINGS.worldScene
      : settings.worldScene;

  return { ...settings, staging, worldScene };
}

interface SimControlsProps {
  readonly patches: readonly Patch[];
  readonly patchId: string | null;
  readonly onPatchChange: (patchId: string) => void;
  readonly settings: SimSettings;
  readonly onSettingsChange: (settings: SimSettings) => void;
  readonly rendering: boolean;
  readonly blocked: boolean;
  readonly onRender: () => void;
}

export function SimControls(props: SimControlsProps) {
  const { patches, patchId, settings, rendering } = props;
  const set = (patch: Partial<SimSettings>) => props.onSettingsChange({ ...settings, ...patch });
  const disabled = rendering;
  const poster = settings.staging === "poster";

  return (
    <form
      aria-label="Render settings"
      className="flex flex-col gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        props.onRender();
      }}
    >
      <Field label="Patch">
        <Select
          size="sm"
          options={patches.map(patchOption)}
          value={patchId}
          onValueChange={props.onPatchChange}
          placeholder="Choose a patch"
          disabled={disabled}
        />
      </Field>
      <Field label="Staging">
        <SegmentedControl
          size="sm"
          fullWidth
          options={STAGING_OPTIONS}
          value={settings.staging}
          onValueChange={(staging) => props.onSettingsChange(withStaging(settings, staging))}
          disabled={disabled}
        />
      </Field>
      <Field label="World">
        <Select
          size="sm"
          options={poster ? POSTER_WORLD_OPTIONS : WORLD_OPTIONS}
          value={settings.worldScene}
          onValueChange={(worldScene) => set({ worldScene })}
          disabled={disabled}
        />
      </Field>
      {poster ? (
        <Field label="Mount">
          <SegmentedControl
            size="sm"
            fullWidth
            options={MOUNT_OPTIONS}
            value={settings.mount}
            onValueChange={(mount) => set({ mount })}
            disabled={disabled}
          />
        </Field>
      ) : null}
      {!poster && isDust2World(settings.worldScene) ? (
        <Field label="Character">
          <SegmentedControl
            size="sm"
            fullWidth
            options={CHARACTER_OPTIONS}
            value={settings.character}
            onValueChange={(character) => set({ character })}
            disabled={disabled}
          />
        </Field>
      ) : null}
      {poster ? null : (
        <Field label="Surface">
          <Select
            size="sm"
            options={SURFACE_OPTIONS}
            value={settings.surfaceType}
            onValueChange={(surfaceType) => set({ surfaceType })}
            disabled={disabled}
          />
        </Field>
      )}
      <Field label="Lighting">
        <SegmentedControl
          size="sm"
          fullWidth
          options={LIGHTING_OPTIONS}
          value={settings.lighting}
          onValueChange={(lighting) => set({ lighting })}
          disabled={disabled}
        />
      </Field>
      <Range
        label="Distance"
        value={settings.distanceM}
        min={1}
        max={12}
        step={0.5}
        format={(value) => `${value.toFixed(1)} m`}
        onChange={(distanceM) => set({ distanceM })}
        disabled={disabled}
      />
      <Range
        label="Azimuth"
        value={settings.azimuthDeg}
        min={-55}
        max={55}
        step={5}
        format={signedDeg}
        onChange={(azimuthDeg) => set({ azimuthDeg })}
        disabled={disabled}
      />
      <Range
        label="Elevation"
        value={settings.elevationDeg}
        min={-25}
        max={35}
        step={5}
        format={signedDeg}
        onChange={(elevationDeg) => set({ elevationDeg })}
        disabled={disabled}
      />
      <div className="grid grid-cols-2 gap-3">
        <Field label="Model">
          <SegmentedControl
            size="sm"
            fullWidth
            options={MODEL_OPTIONS}
            value={settings.model}
            onValueChange={(model) => set({ model })}
            disabled={disabled}
          />
        </Field>
        <Field label="SPP">
          <SegmentedControl
            size="sm"
            fullWidth
            options={SPP_OPTIONS}
            value={settings.spp}
            onValueChange={(spp) => set({ spp })}
            disabled={disabled}
          />
        </Field>
      </div>
      <Field label="Seed">
        <NumberField
          size="sm"
          min={0}
          max={2_147_483_647}
          step={1}
          value={settings.seed}
          onValueChange={(seed) => set({ seed: seed ?? DEFAULT_SIM_SETTINGS.seed })}
          format={{ useGrouping: false }}
          disabled={disabled}
        />
      </Field>
      <Button
        type="submit"
        status={rendering ? "pending" : "idle"}
        pendingLabel="Rendering"
        disabled={rendering || props.blocked || patchId === null}
        className="w-full"
      >
        <Play />
        Render 3D
      </Button>
    </form>
  );
}

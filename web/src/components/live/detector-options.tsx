import { CaretRight } from "@phosphor-icons/react";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import type { LiveDefenseStatus } from "../../api/schema";
import { InlineSelect, Section, SelectField, SwitchField } from "../ui/fields";
import {
  DILATIONS,
  FILLS,
  GATE_PICKS,
  GATES,
  HEATMAPS,
  type LiveOptions,
  MODES,
  PIXEL_THRESHOLDS,
  type ResolvedOptions,
} from "./options";

export interface DetectorProps {
  readonly status: LiveDefenseStatus | null;
  readonly options: LiveOptions;
  readonly resolved: ResolvedOptions;
  readonly onChange: (change: Partial<LiveOptions>) => void;
}

const versionsOf = (status: LiveDefenseStatus | null) =>
  (status?.available_versions ?? []).map(({ id, label }) => ({
    value: id,
    label: label.replace(/ \((.+)\)$/, " $1"),
  }));

const modesOf = ({ version }: ResolvedOptions) =>
  MODES.filter((mode) => mode.value !== "haiku" || version?.has_haiku);

/** The choices that matter before a source opens. */
export function DetectorPicks({ status, options, resolved, onChange }: DetectorProps) {
  return (
    <>
      {resolved.version ? (
        <InlineSelect
          label="Version"
          options={versionsOf(status)}
          value={resolved.version.id}
          onChange={(version) => onChange({ version })}
        />
      ) : null}
      <InlineSelect
        label="Model"
        options={modesOf(resolved)}
        value={resolved.mode}
        onChange={(mode) => onChange({ mode })}
      />
      <InlineSelect
        label="Sensitivity"
        options={GATE_PICKS}
        value={options.gate}
        onChange={(gate) => onChange({ gate })}
      />
    </>
  );
}

export function DetectorOptions({ status, options, resolved, onChange }: DetectorProps) {
  return (
    <Section title="Detector">
      {resolved.version ? (
        <SelectField
          label="Version"
          options={versionsOf(status)}
          value={resolved.version.id}
          onChange={(version) => onChange({ version })}
        />
      ) : null}
      <SelectField
        label="Model"
        options={modesOf(resolved)}
        value={resolved.mode}
        onChange={(mode) => onChange({ mode })}
      />
      <SelectField
        label="Sensitivity"
        options={GATES}
        value={options.gate}
        onChange={(gate) => onChange({ gate })}
      />
      <SelectField
        label="Patch fill"
        options={FILLS}
        value={options.fill}
        onChange={(fill) => onChange({ fill })}
      />
      <Collapsible>
        <CollapsibleTrigger className="group flex h-10 w-full items-center justify-between text-ink touch:h-13 touch:text-[15px]">
          More
          <CaretRight
            size={12}
            aria-hidden
            className="text-dim transition-[rotate] duration-200 group-data-open:rotate-90"
          />
        </CollapsibleTrigger>
        <CollapsiblePanel className="divide-y divide-line *:first:border-t *:first:border-line">
          <SelectField
            label="Heatmap"
            options={HEATMAPS}
            value={options.heatmapStyle}
            onChange={(heatmapStyle) => onChange({ heatmapStyle })}
          />
          <SelectField
            label="Mask margin"
            options={DILATIONS}
            value={options.dilation}
            onChange={(dilation) => onChange({ dilation })}
          />
          <SelectField
            label="Mask threshold"
            options={PIXEL_THRESHOLDS}
            value={options.pixelThreshold}
            onChange={(pixelThreshold) => onChange({ pixelThreshold })}
          />
          <SwitchField
            label="YOLO boxes"
            checked={options.runYolo}
            onChange={(runYolo) => onChange({ runYolo })}
          />
          <SwitchField
            label="Motion tracking"
            checked={options.temporal}
            onChange={(temporal) => onChange({ temporal })}
          />
        </CollapsiblePanel>
      </Collapsible>
    </Section>
  );
}

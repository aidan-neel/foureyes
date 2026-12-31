import { CaretRight } from "@phosphor-icons/react";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import type { LiveDefenseStatus } from "../../api/schema";
import { Section, SelectField, SwitchField } from "../ui/fields";
import {
  DILATIONS,
  FILLS,
  GATES,
  HEATMAPS,
  type LiveOptions,
  MODES,
  PIXEL_THRESHOLDS,
  type ResolvedOptions,
} from "./options";

interface DetectorOptionsProps {
  readonly status: LiveDefenseStatus | null;
  readonly options: LiveOptions;
  readonly resolved: ResolvedOptions;
  readonly onChange: (change: Partial<LiveOptions>) => void;
}

export function DetectorOptions({ status, options, resolved, onChange }: DetectorOptionsProps) {
  const versions = (status?.available_versions ?? []).map(({ id, label }) => ({
    value: id,
    label: label.replace(/ \((.+)\)$/, ", $1"),
  }));
  const modes = MODES.filter((mode) => mode.value !== "haiku" || resolved.version?.has_haiku);

  return (
    <Section title="Detector">
      {resolved.version ? (
        <SelectField
          label="Version"
          options={versions}
          value={resolved.version.id}
          onChange={(version) => onChange({ version })}
        />
      ) : null}
      <SelectField
        label="Model"
        options={modes}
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
        <CollapsibleTrigger className="group flex h-8 w-full items-center justify-between text-dim transition-colors duration-100 hover:text-ink max-md:h-12 max-md:text-[15px]">
          More
          <CaretRight
            size={12}
            aria-hidden
            className="transition-[rotate] duration-200 group-data-open:rotate-90"
          />
        </CollapsibleTrigger>
        <CollapsiblePanel>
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

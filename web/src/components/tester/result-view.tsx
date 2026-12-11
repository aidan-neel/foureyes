import { cn, SegmentedControl } from "@neel-ui/react";
import { useState } from "react";
import type { ModelResult, RenderResponse, Verdict } from "../../api/photoreal-schema";
import {
  cmToInches,
  formatCm,
  formatConf,
  formatInches,
  formatMs,
  humanize,
  modelLabel,
} from "../../lib/format";
import { BoxedImage, type Region } from "./boxed-image";
import { PatchMetrics } from "./patch-metrics";

const verdictTone = (verdict: Verdict) => {
  if (verdict.success) return "text-success";
  if (verdict.kind === "not_detected_clean" || verdict.kind === "no_fake_target") {
    return "text-fg-muted";
  }

  return "text-warning";
};

function region(result: RenderResponse): Region | null {
  if (result.objective === "fni") {
    return result.target_box ? { box: result.target_box, label: "target" } : null;
  }

  return result.patch_box ? { box: result.patch_box, label: "patch" } : null;
}

function boxCount(count: number, target: string) {
  if (target === "person") return count === 1 ? "1 person" : `${count} people`;

  return `${count} ${humanize(target)} ${count === 1 ? "box" : "boxes"}`;
}

function ModelName({ model }: { readonly model: ModelResult }) {
  return (
    <>
      {modelLabel(model.model)}
      {model.held_out ? <span className="ml-1.5 text-fg-faint text-meta">held out</span> : null}
    </>
  );
}

interface VerdictTableProps {
  readonly result: RenderResponse;
  readonly selected: string;
}

function VerdictTable({ result, selected }: VerdictTableProps) {
  const confLabel = result.objective === "fni" ? "Person conf" : "Fake person conf";

  return (
    <table className="w-full text-label tabular-nums">
      <caption className="sr-only">Verdict per model</caption>
      <thead>
        <tr className="text-left text-fg-muted text-meta">
          <th scope="col" className="py-2 pr-3 font-normal">
            Model
          </th>
          <th scope="col" className="py-2 pr-3 font-normal">
            {confLabel}
          </th>
          <th scope="col" className="py-2 font-normal">
            Verdict
          </th>
        </tr>
      </thead>
      <tbody>
        {result.models.map((model) => (
          <tr
            key={model.model}
            className={cn("border-line border-t", model.model === selected && "bg-primary/8")}
          >
            <th scope="row" className="py-2 pr-3 pl-1 text-left font-normal">
              <ModelName model={model} />
            </th>
            <td className="whitespace-nowrap py-2 pr-3 font-mono">
              {formatConf(model.clean_conf)} → {formatConf(model.patched_conf)}
            </td>
            <td className={cn("py-2", verdictTone(model.verdict))}>{model.verdict.text}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

interface ResultViewProps {
  readonly result: RenderResponse;
  readonly heldOut: string;
}

export function ResultView({ result, heldOut }: ResultViewProps) {
  const [chosen, setChosen] = useState(result.models[0]?.model ?? "");
  const model = result.models.find((item) => item.model === chosen) ?? result.models[0];
  const area = region(result);
  const target = humanize(result.target_class);
  const options = result.models.map((item) => ({
    value: item.model,
    label: modelLabel(item.model),
  }));

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="min-w-0 font-semibold text-title">
          {result.patch_label} on {result.photo_label}
        </h2>
        <p className="font-mono text-fg-muted text-meta">
          {result.device} · {result.drape_id} · {formatMs(result.elapsed_ms)} · conf ≥{" "}
          {result.conf_threshold} · {formatCm(result.physical_side_cm)} (
          {formatInches(cmToInches(result.physical_side_cm))})
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <span id="boxes-label" className="text-fg-muted text-label">
          Boxes from
        </span>
        <SegmentedControl
          size="sm"
          aria-labelledby="boxes-label"
          options={options}
          value={model?.model ?? ""}
          onValueChange={setChosen}
        />
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <BoxedImage
          title="Clean"
          caption={model ? boxCount(model.clean_people.length, result.target_class) : ""}
          src={result.clean_image}
          width={result.width}
          height={result.height}
          people={model?.clean_people ?? []}
          region={area}
          boxLabel={target}
        />
        <BoxedImage
          title="Patched"
          caption={model ? boxCount(model.patched_people.length, result.target_class) : ""}
          src={result.patched_image}
          width={result.width}
          height={result.height}
          people={model?.patched_people ?? []}
          region={area}
          boxLabel={target}
        />
      </div>
      <VerdictTable result={result} selected={model?.model ?? ""} />
      {result.notes.length > 0 ? (
        <ul aria-label="Render notes" className="flex flex-col gap-1 text-fg-muted text-meta">
          {result.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
      <PatchMetrics patch={result.patch} heldOut={heldOut} />
    </div>
  );
}

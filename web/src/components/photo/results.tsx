import type { GalleryPatch, Objective, RenderResponse } from "../../api/photoreal-schema";
import { formatRate, modelLabel } from "../../lib/format";
import { Section } from "../ui/fields";
import { DataTable } from "../ui/table";
import { VERDICT_LABELS } from "./verdict";

const asPercent = (value: number) => (value > 0 ? `${Math.round(value * 100)}%` : "–");

function ModelName({ model, heldOut }: { readonly model: string; readonly heldOut: boolean }) {
  return (
    <>
      {modelLabel(model)}
      {heldOut ? <span className="ml-2 font-normal text-dim">Held out</span> : null}
    </>
  );
}

interface VerdictTableProps {
  readonly result: RenderResponse;
  readonly shown: string;
  readonly onShow: (model: string) => void;
}

export function VerdictTable({ result, shown, onShow }: VerdictTableProps) {
  return (
    <Section title="Models">
      <DataTable
        label="Models"
        head={["Model", "Clean", "Patched", "Result"]}
        rows={result.models.map(({ model, held_out, clean_conf, patched_conf, verdict }) => ({
          key: model,
          selected: model === shown,
          onSelect: () => onShow(model),
          cells: [
            <ModelName key="name" model={model} heldOut={held_out} />,
            asPercent(clean_conf),
            asPercent(patched_conf),
            <span key="verdict" className={verdict.success ? "text-patch-ink" : undefined}>
              {VERDICT_LABELS[verdict.kind]}
            </span>,
          ],
        }))}
      />
    </Section>
  );
}

const METRICS: Record<Objective, readonly (readonly [key: string, label: string])[]> = {
  fni: [
    ["clean_recall", "Clean"],
    ["patched_recall", "Patched"],
    ["recall_drop", "Drop"],
  ],
  fpi: [
    ["hallucination_rate", "Patch"],
    ["control_hallucination_rate", "Plain cloth"],
  ],
};

interface BenchmarkProps {
  readonly patch: GalleryPatch;
  readonly heldOut: string;
}

export function Benchmark({ patch, heldOut }: BenchmarkProps) {
  const { metrics, render_objective: objective } = patch;
  if (!metrics) return null;
  const columns = METRICS[objective];

  return (
    <Section
      title={objective === "fni" ? "People found" : "Fake people seen"}
      action={
        metrics.json_url ? (
          <a
            href={metrics.json_url}
            target="_blank"
            rel="noreferrer"
            className="rounded-lg px-2 text-dim transition-colors duration-100 hover:text-ink"
          >
            {metrics.image_count} photos
          </a>
        ) : (
          <span className="px-2 text-dim tabular-nums">{metrics.image_count} photos</span>
        )
      }
    >
      <DataTable
        label="Benchmark"
        head={["Model", ...columns.map(([, label]) => label)]}
        rows={Object.entries(metrics.per_model).map(([model, values]) => ({
          key: model,
          cells: [
            <ModelName key="name" model={model} heldOut={model === heldOut} />,
            ...columns.map(([key]) => formatRate(values[key])),
          ],
        }))}
      />
    </Section>
  );
}

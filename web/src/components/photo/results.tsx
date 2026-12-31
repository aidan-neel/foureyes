import type { GalleryPatch, Objective, RenderResponse } from "../../api/photoreal-schema";
import { modelLabel } from "../../lib/format";
import { Key, PairedBars } from "../ui/bars";
import { Section } from "../ui/fields";
import { VERDICT_LABELS } from "./verdict";

const CLEAN = "var(--mark-person)";
const PATCH = "var(--mark-patch)";
const CLOTH = "var(--faint)";

interface VerdictBarsProps {
  readonly result: RenderResponse;
  readonly shown: string;
  readonly onShow: (model: string) => void;
}

export function VerdictBars({ result, shown, onShow }: VerdictBarsProps) {
  return (
    <Section
      title="Confidence"
      action={
        <span className="flex gap-3">
          <Key color={CLEAN}>Clean</Key>
          <Key color={PATCH}>Patched</Key>
        </span>
      }
    >
      <PairedBars
        colors={[CLEAN, PATCH]}
        rows={result.models.map(({ model, held_out, clean_conf, patched_conf, verdict }) => ({
          key: model,
          name: modelLabel(model),
          note: held_out ? "Held out" : undefined,
          values: [clean_conf, patched_conf],
          result: (
            <span className={verdict.success ? "font-medium text-patch-ink" : "text-dim"}>
              {VERDICT_LABELS[verdict.kind]}
            </span>
          ),
          selected: model === shown,
          onSelect: () => onShow(model),
        }))}
      />
    </Section>
  );
}

const BENCHMARKS: Record<
  Objective,
  {
    readonly title: string;
    readonly metrics: readonly [string, string];
    readonly labels: readonly [string, string];
    readonly colors: readonly [string, string];
  }
> = {
  fni: {
    title: "People found",
    metrics: ["clean_recall", "patched_recall"],
    labels: ["Clean", "Patched"],
    colors: [CLEAN, PATCH],
  },
  fpi: {
    title: "Fake people seen",
    metrics: ["control_hallucination_rate", "hallucination_rate"],
    labels: ["Plain cloth", "Patch"],
    colors: [CLOTH, PATCH],
  },
};

interface BenchmarkProps {
  readonly patch: GalleryPatch;
  readonly heldOut: string;
}

export function Benchmark({ patch, heldOut }: BenchmarkProps) {
  const { metrics, render_objective: objective } = patch;
  if (!metrics) return null;
  const { title, metrics: keys, labels, colors } = BENCHMARKS[objective];
  const count = `${metrics.image_count} photos`;

  return (
    <Section
      title={title}
      action={
        <span className="flex items-center gap-3">
          <Key color={colors[0]}>{labels[0]}</Key>
          <Key color={colors[1]}>{labels[1]}</Key>
          {metrics.json_url ? (
            <a
              href={metrics.json_url}
              target="_blank"
              rel="noreferrer"
              className="text-small text-dim underline underline-offset-2 transition-colors duration-100 hover:text-ink"
            >
              {count}
            </a>
          ) : (
            <span className="text-small text-dim">{count}</span>
          )}
        </span>
      }
    >
      <PairedBars
        colors={colors}
        rows={Object.entries(metrics.per_model).map(([model, values]) => ({
          key: model,
          name: modelLabel(model),
          note: model === heldOut ? "Held out" : undefined,
          values: [values[keys[0]], values[keys[1]]],
        }))}
      />
    </Section>
  );
}

import type { GalleryPatch, Objective, RenderResponse } from "../../api/photoreal-schema";
import { formatPercent, modelLabel } from "../../lib/format";
import { Bar, Key, PairedBars } from "../ui/bars";
import { ChoiceCard } from "../ui/choice-card";
import { Card } from "../ui/fields";
import { VERDICT_LABELS } from "./verdict";

const CLEAN = "var(--mark-person)";
const PATCH = "var(--mark-patch)";
const CLOTH = "var(--faint)";

interface VerdictCardsProps {
  readonly result: RenderResponse;
  readonly shown: string;
  readonly onShow: (model: string) => void;
}

/** What each model made of the picture. The chosen one draws the boxes. */
export function VerdictCards({ result, shown, onShow }: VerdictCardsProps) {
  return (
    <fieldset aria-label="Model" className="fade-in grid shrink-0 grid-cols-3 gap-2">
      {result.models.map(({ model, held_out, clean_conf, patched_conf, verdict }) => (
        <ChoiceCard
          key={model}
          title={modelLabel(model)}
          mark={
            held_out ? <span className="text-small text-dim max-md:hidden">Held out</span> : null
          }
          detail={
            <span className={verdict.success ? "text-patch-ink" : undefined}>
              {VERDICT_LABELS[verdict.kind]}
            </span>
          }
          selected={model === shown}
          onSelect={() => onShow(model)}
        >
          <span className="mt-2 grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-0.5 text-small tabular-nums max-md:gap-x-2">
            <Bar value={clean_conf} color={CLEAN} />
            <span className="text-right text-dim">{formatPercent(clean_conf)}</span>
            <Bar value={patched_conf} color={PATCH} />
            <span className="text-right text-ink">{formatPercent(patched_conf)}</span>
          </span>
        </ChoiceCard>
      ))}
    </fieldset>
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
    <Card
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
    </Card>
  );
}

import type { GalleryPatch, Objective } from "../../api/photoreal-schema";
import { formatConf, formatRate, humanize, modelLabel } from "../../lib/format";

interface Metric {
  readonly key: string;
  readonly label: string;
  readonly format: (value: number | undefined) => string;
}

const metricsFor = (objective: Objective, target: string): readonly Metric[] =>
  objective === "fni"
    ? [
        { key: "clean_recall", label: "Clean recall", format: formatRate },
        { key: "patched_recall", label: "Patched recall", format: formatRate },
        { key: "recall_drop", label: "Recall drop", format: formatRate },
        { key: "mean_conf_drop", label: "Conf drop", format: formatConf },
      ]
    : [
        { key: "hallucination_rate", label: `Fake ${humanize(target)}`, format: formatRate },
        { key: "control_hallucination_rate", label: "Plain cloth", format: formatRate },
        { key: "mean_patched_on_cloth_conf", label: "Banner conf", format: formatConf },
      ];

const HEADLINE_KEY: Record<Objective, string> = { fni: "recall_drop", fpi: "hallucination_rate" };

export function headlineMetric(patch: GalleryPatch, model: string) {
  const summary = patch.metrics;
  const value = summary?.per_model[model]?.[HEADLINE_KEY[patch.render_objective]];
  if (!summary || value === undefined) return null;

  const what =
    patch.render_objective === "fni" ? "recall drop" : `fake ${humanize(patch.target_class)}`;

  return { label: `${summary.split} ${what}`, value };
}

const formatDate = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toISOString().slice(0, 10);
};

function MissingMetrics({ patch }: { readonly patch: GalleryPatch | null }) {
  if (!patch) {
    return (
      <p className="text-fg-muted text-meta">
        Uploaded patches have no stored metrics. Pick a patch from the gallery to compare against
        its benchmark.
      </p>
    );
  }

  const score = patch.trained_score;

  return (
    <p className="text-fg-muted text-meta">
      {patch.metrics_note ?? `${patch.name} has no benchmark on this compositor.`}
      {score ? ` Its trainer recorded ${score.label} of ${formatRate(score.value)}.` : ""}
    </p>
  );
}

interface PatchMetricsProps {
  readonly patch: GalleryPatch | null;
  readonly heldOut: string;
}

export function PatchMetrics({ patch, heldOut }: PatchMetricsProps) {
  const summary = patch?.metrics;
  if (!patch || !summary) return <MissingMetrics patch={patch} />;

  const metrics = metricsFor(patch.render_objective, patch.target_class);
  const title = patch.frozen ? `Frozen ${summary.split} metrics` : `${summary.split} metrics`;
  const when = patch.frozen ? ` · frozen ${formatDate(patch.frozen.frozen_at)}` : " · not frozen";

  return (
    <section aria-labelledby="metrics-heading" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 id="metrics-heading" className="font-medium text-body first-letter:uppercase">
          {title}
        </h3>
        <span className="text-fg-muted text-meta">
          {summary.image_count} photos{when}
        </span>
        {summary.json_url ? (
          <a
            href={summary.json_url}
            target="_blank"
            rel="noreferrer"
            className="font-mono text-fg-muted text-meta underline-offset-2 hover:text-fg hover:underline"
          >
            benchmark JSON
          </a>
        ) : null}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[420px] text-label tabular-nums">
          <thead>
            <tr className="text-left text-fg-muted text-meta">
              <th scope="col" className="py-2 pr-4 font-normal">
                Model
              </th>
              {metrics.map((metric) => (
                <th key={metric.key} scope="col" className="py-2 pr-4 text-right font-normal">
                  {metric.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono">
            {Object.entries(summary.per_model).map(([model, values]) => (
              <tr key={model} className="border-line border-t">
                <th scope="row" className="py-2 pr-4 text-left font-normal font-sans">
                  {modelLabel(model)}
                  {model === heldOut ? (
                    <span className="ml-1.5 text-fg-faint text-meta">held out</span>
                  ) : null}
                </th>
                {metrics.map((metric) => (
                  <td key={metric.key} className="py-2 pr-4 text-right">
                    {metric.format(values[metric.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

import type { FrozenPatch, Objective } from "../../api/photoreal-schema";
import { formatConf, formatRate, modelLabel } from "../../lib/format";

interface Metric {
  readonly key: string;
  readonly label: string;
  readonly format: (value: number | undefined) => string;
}

const METRICS: Record<Objective, readonly Metric[]> = {
  fni: [
    { key: "clean_recall", label: "Clean recall", format: formatRate },
    { key: "patched_recall", label: "Patched recall", format: formatRate },
    { key: "recall_drop", label: "Recall drop", format: formatRate },
    { key: "mean_conf_drop", label: "Conf drop", format: formatConf },
  ],
  fpi: [
    { key: "hallucination_rate", label: "Fake person", format: formatRate },
    { key: "control_hallucination_rate", label: "Plain cloth", format: formatRate },
    { key: "mean_patched_on_cloth_conf", label: "Banner conf", format: formatConf },
  ],
};

const HEADLINE: Record<Objective, { readonly key: string; readonly label: string }> = {
  fni: { key: "recall_drop", label: "test recall drop" },
  fpi: { key: "hallucination_rate", label: "test fake person" },
};

const summaryOf = (patch: FrozenPatch) => patch.test ?? patch.val;

export function headlineMetric(patch: FrozenPatch, model: string) {
  const headline = HEADLINE[patch.objective];
  const value = summaryOf(patch)?.per_model[model]?.[headline.key];

  return value === undefined ? null : { label: headline.label, value };
}

const formatDate = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toISOString().slice(0, 10);
};

interface FrozenMetricsProps {
  readonly frozen: FrozenPatch | null;
  readonly heldOut: string;
}

export function FrozenMetrics({ frozen, heldOut }: FrozenMetricsProps) {
  if (!frozen) {
    return (
      <p className="text-fg-muted text-meta">
        Uploaded patches have no frozen metrics. Only patches frozen under runs/photoreal/ have a
        locked test score.
      </p>
    );
  }

  const summary = summaryOf(frozen);
  const metrics = METRICS[frozen.objective];

  if (!summary) {
    return (
      <p className="text-fg-muted text-meta">
        Metrics unavailable: {frozen.id}'s benchmark files could not be read.
      </p>
    );
  }

  return (
    <section aria-labelledby="frozen-heading" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 id="frozen-heading" className="font-medium text-body">
          Frozen {summary.split} metrics
        </h3>
        <span className="text-fg-muted text-meta">
          {summary.image_count} photos · frozen {formatDate(frozen.frozen_at)}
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

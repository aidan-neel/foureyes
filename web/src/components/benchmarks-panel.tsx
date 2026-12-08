import { EmptyState, Pill, SegmentedControl } from "@neel-ui/react";
import { useId, useState } from "react";
import type { Benchmarks, Comparison, HillclimbRow, Suite } from "../api/schema";
import {
  formatConf,
  formatRate,
  formatSigned,
  humanize,
  MODE_LABELS,
  shortSuite,
} from "../lib/format";
import { ZoomImage } from "./media";

const HERO_SUITE = "suite_v3_epson_matte";

const CHART_LABELS: Record<string, string> = {
  overview: "Overview",
  hillclimb: "Hillclimb",
  pareto: "Pareto Frontier",
  dumbbell: "Condition Dumbbell",
  gallery: "Gallery",
};
const CHART_ORDER = Object.keys(CHART_LABELS);

const chartRank = (key: string) => {
  const rank = CHART_ORDER.indexOf(key);
  return rank === -1 ? CHART_ORDER.length : rank;
};

interface ArenaRow {
  readonly key: string;
  readonly preset: string;
  readonly mode: Comparison["mode"];
  readonly model: string;
  readonly asr2d: number | null;
  readonly asr3d: number | null;
  readonly world2d: number | null;
  readonly world3d: number | null;
  readonly conf3d: number | null;
}

function arenaRows(comparisons: readonly Comparison[]): ArenaRow[] {
  const rows = comparisons.flatMap((comparison) =>
    Object.entries(comparison.trained_3d.per_model).map(([model, after]) => {
      const before = comparison.baseline_2d.per_model[model];

      return {
        key: `${comparison.preset_name}-${model}`,
        preset: comparison.preset_name,
        mode: comparison.mode,
        model: model.replace(".pt", ""),
        asr2d: before?.attack_success_rate ?? null,
        asr3d: after.attack_success_rate,
        world2d: before?.full_world_asr ?? null,
        world3d: after.full_world_asr ?? null,
        conf3d: after.mean_patched_conf,
      };
    }),
  );

  return rows.sort((a, b) => (b.asr3d ?? -1) - (a.asr3d ?? -1));
}

function gainTone(row: ArenaRow) {
  if (row.asr2d === null || row.asr3d === null) return "text-fg-muted";
  if (row.asr3d > row.asr2d) return "text-success";
  return row.asr3d < row.asr2d ? "text-danger" : "text-fg-muted";
}

const HEAD = "py-2 pr-4 text-right font-normal";
const CELL = "py-2 pr-4 text-right";

function ArenaTable({ suite }: { readonly suite: Suite }) {
  const rows = arenaRows(suite.comparisons);
  if (rows.length === 0) return <EmptyState title="No comparisons" compact />;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Preset
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Model
            </th>
            <th scope="col" className={HEAD}>
              2D ASR
            </th>
            <th scope="col" className={HEAD}>
              3D ASR
            </th>
            <th scope="col" className={HEAD}>
              Gain
            </th>
            <th scope="col" className={HEAD}>
              World 2D
            </th>
            <th scope="col" className={HEAD}>
              World 3D
            </th>
            <th scope="col" className="py-2 text-right font-normal">
              Conf 3D
            </th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {rows.map((row) => (
            <tr key={row.key} className="border-line border-t">
              <th scope="row" className="py-2 pr-4 text-left font-normal font-sans">
                <span className="mr-2">{humanize(row.preset)}</span>
                <Pill size="sm">{MODE_LABELS[row.mode]}</Pill>
              </th>
              <td className="py-2 pr-4 text-fg-secondary">{row.model}</td>
              <td className={CELL}>{formatRate(row.asr2d)}</td>
              <td className={`${CELL} font-medium text-fg`}>{formatRate(row.asr3d)}</td>
              <td className={`${CELL} ${gainTone(row)}`}>
                {row.asr2d === null || row.asr3d === null
                  ? "–"
                  : `${formatSigned((row.asr3d - row.asr2d) * 100)} pt`}
              </td>
              <td className={CELL}>{formatRate(row.world2d)}</td>
              <td className={CELL}>{formatRate(row.world3d)}</td>
              <td className="py-2 text-right">{formatConf(row.conf3d)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function verdictTone(verdict: string) {
  const value = verdict.toLowerCase();
  if (value.startsWith("kept") || value.startsWith("keep")) return "success";
  if (value.startsWith("revert") || value.startsWith("reject")) return "danger";
  return "neutral";
}

function HillclimbTable({ rows }: { readonly rows: readonly HillclimbRow[] }) {
  if (rows.length === 0) return <EmptyState title="No hillclimb rounds" compact />;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              #
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Subsystem
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Hypothesis
            </th>
            <th scope="col" className={HEAD}>
              Δ
            </th>
            <th scope="col" className={HEAD}>
              Tests
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Verdict
            </th>
            <th scope="col" className="py-2 font-normal">
              Commit
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.round}-${row.subsystem}`} className="border-line border-t align-top">
              <td className="py-2 pr-4 font-mono text-fg-muted">{row.round}</td>
              <td className="py-2 pr-4 font-mono whitespace-nowrap">{row.subsystem}</td>
              <td className="max-w-[30rem] py-2 pr-4">
                <p
                  className="line-clamp-2"
                  title={row.note ? `${row.hypothesis}\n\n${row.note}` : row.hypothesis}
                >
                  {row.hypothesis}
                </p>
                <p className="truncate font-mono text-fg-faint text-meta" title={row.after}>
                  {row.after}
                </p>
              </td>
              <td className={`${CELL} max-w-40 truncate font-mono`} title={row.delta}>
                {row.delta}
              </td>
              <td className={`${CELL} font-mono`}>{row.tests}</td>
              <td className="py-2 pr-4">
                <Pill size="sm" tone={verdictTone(row.verdict)}>
                  {row.verdict}
                </Pill>
              </td>
              <td className="py-2 font-mono text-fg-muted">{row.commit.slice(0, 7)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SuiteFacts({ suite }: { readonly suite: Suite }) {
  const facts = [
    `${suite.train_steps} steps`,
    `batch ${suite.batch_size}`,
    `train ${suite.train_models.map((model) => model.replace(".pt", "")).join("+")}`,
    `${suite.eval_samples} eval`,
    `${suite.eval_spp} spp`,
  ];

  return (
    <ul aria-label="Suite settings" className="flex flex-wrap gap-1.5">
      {facts.map((fact) => (
        <li key={fact}>
          <Pill size="sm" face="code">
            {fact}
          </Pill>
        </li>
      ))}
    </ul>
  );
}

function Heading({ children }: { readonly children: string }) {
  return <h3 className="font-medium text-body">{children}</h3>;
}

export function BenchmarksPanel({ benchmarks }: { readonly benchmarks: Benchmarks }) {
  const { suites, hillclimb_log: hillclimb } = benchmarks;
  const fallback = suites.find((item) => item.suite === HERO_SUITE) ?? suites[0];
  const [suiteId, setSuiteId] = useState(fallback?.suite ?? "");
  const labelId = useId();
  const suite = suites.find((item) => item.suite === suiteId) ?? fallback;
  const options = suites.map((item) => ({ value: item.suite, label: shortSuite(item.label) }));
  const charts = suite
    ? Object.entries(suite.charts).sort(([a], [b]) => chartRank(a) - chartRank(b))
    : [];

  return (
    <div className="flex flex-col gap-8">
      {suite ? (
        <>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
            <span id={labelId} className="text-fg-muted text-label">
              Suite
            </span>
            <SegmentedControl
              size="sm"
              aria-labelledby={labelId}
              options={options}
              value={suite.suite}
              onValueChange={setSuiteId}
            />
            <SuiteFacts suite={suite} />
          </div>
          <section aria-label="Arena" className="flex flex-col gap-2">
            <Heading>Arena</Heading>
            <ArenaTable suite={suite} />
          </section>
          {charts.length > 0 ? (
            <section aria-label="Charts" className="flex flex-col gap-3">
              <Heading>Charts</Heading>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {charts.map(([key, url]) => (
                  <ZoomImage key={key} src={url} title={CHART_LABELS[key] ?? humanize(key)} />
                ))}
              </div>
            </section>
          ) : null}
        </>
      ) : (
        <EmptyState title="No benchmark suites" compact />
      )}
      <section aria-label="Hillclimb log" className="flex flex-col gap-2">
        <div className="flex items-center gap-2">
          <Heading>Hillclimb</Heading>
          <Pill size="sm" face="code">
            decision.tsv
          </Pill>
        </div>
        <HillclimbTable rows={hillclimb} />
      </section>
    </div>
  );
}

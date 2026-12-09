import { cn, EmptyState, Markdown, Pill, SegmentedControl, Switch } from "@neel-ui/react";
import { useId, useState } from "react";
import type { Defense, DefenseRun, DefenseSuite, RecipeResult } from "../api/schema";
import { formatRate, formatSigned, humanize } from "../lib/format";
import {
  CELL,
  CleanCostTable,
  DetectionTable,
  formatAuroc,
  GroupRates,
  HEAD,
  MitigationTable,
  recipeLabel,
} from "./defense-tables";
import { Stat, ZoomImage } from "./media";

const SUITE_INFO: Record<string, { readonly label: string; readonly about: string }> = {
  test_id: { label: "v1 Test", about: "Held-out v1 renders, same distribution as training" },
  dust2_fni: { label: "Dust II FNI", about: "20 T-shirt FNI holdout patches on CS2 agents" },
  dust2_fpi: { label: "Dust II FPI", about: "16 FPI holdout patches on the Dust II poster" },
  apricot: { label: "APRICOT", about: "720 real photos of printed patches, clean lineage" },
  apricot_tainted: { label: "APRICOT Tainted", about: "153 photos whose lineage saw calibration" },
  coco_reserved: { label: "COCO Reserved", about: "500 clean photos no attack ever drew" },
};

const SUITE_ORDER = Object.keys(SUITE_INFO);

const suiteRank = (suite: string) => {
  const rank = SUITE_ORDER.indexOf(suite);
  return rank === -1 ? SUITE_ORDER.length : rank;
};

const suiteLabel = (suite: string) => SUITE_INFO[suite]?.label ?? humanize(suite);

const formatUtc = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : `${date.toISOString().slice(0, 16).replace("T", " ")} UTC`;
};

const mean = (values: readonly number[]) =>
  values.length === 0 ? null : values.reduce((sum, value) => sum + value, 0) / values.length;

const frozenResult = (suite: DefenseSuite): RecipeResult | null =>
  suite.mitigation?.results.find((result) => result.frozen) ?? null;

function mitigationHeadline(suite: DefenseSuite) {
  const result = frozenResult(suite);
  if (!result) return "–";

  const recovered = (rows: RecipeResult["fni"]) =>
    mean(rows.flatMap((row) => (row.recovery === null ? [] : [row.recovery])));
  const fni = recovered(result.fni);
  const fpi = recovered(result.fpi);
  const mapDeltas = result.negatives_cost.flatMap((cost) =>
    cost.map50_before === null || cost.map50_after === null
      ? []
      : [cost.map50_after - cost.map50_before],
  );
  const mapCost = mean(mapDeltas);
  const parts = [
    fni === null ? null : `FNI ${formatRate(fni)} recovered`,
    fpi === null ? null : `FPI ${formatRate(fpi)} removed`,
    mapCost === null ? null : `mAP50 ${formatSigned(mapCost * 100, 2)} pt`,
  ];

  return parts.filter(Boolean).join(" · ") || "–";
}

const primaryRow = (suite: DefenseSuite, primary: string) =>
  suite.detection.find((row) => row.detector === primary) ?? null;

interface OverviewProps {
  readonly run: DefenseRun;
  readonly suites: readonly DefenseSuite[];
  readonly selected: string;
  readonly onSelect: (suite: string) => void;
}

function SuiteOverview({ run, suites, selected, onSelect }: OverviewProps) {
  const primary = run.frozen.primary_detector;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[860px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Test suite
            </th>
            <th scope="col" className={HEAD}>
              Pos / Neg
            </th>
            <th scope="col" className={HEAD}>
              AUROC
            </th>
            <th scope="col" className={HEAD}>
              TPR @1%
            </th>
            <th scope="col" className={HEAD}>
              TPR @5%
            </th>
            <th scope="col" className={HEAD}>
              FPR @5%
            </th>
            <th scope="col" className="py-2 text-left font-normal">
              Frozen mitigation
            </th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {suites.map((suite) => {
            const row = primaryRow(suite, primary);
            const active = suite.suite === selected;

            return (
              <tr
                key={suite.suite}
                className={cn("border-line border-t", active && "bg-primary/8")}
              >
                <th scope="row" className="py-1 pr-4 text-left font-normal font-sans">
                  <button
                    type="button"
                    aria-pressed={active}
                    onClick={() => onSelect(suite.suite)}
                    className="flex w-full flex-col items-start rounded-md px-2 py-1 text-left outline-none transition-colors hover:bg-fg/5 focus-visible:ring-2 focus-visible:ring-primary motion-reduce:transition-none"
                  >
                    <span className={cn("font-medium", active ? "text-fg" : "text-fg-secondary")}>
                      {suiteLabel(suite.suite)}
                    </span>
                    <span className="text-fg-faint text-meta">
                      {SUITE_INFO[suite.suite]?.about}
                    </span>
                  </button>
                </th>
                <td className={CELL}>{row ? `${row.positives} / ${row.negatives}` : "–"}</td>
                <td className={cn(CELL, "font-medium text-fg")}>{formatAuroc(row?.auroc)}</td>
                <td className={CELL}>{formatRate(row?.tpr["1%"])}</td>
                <td className={CELL}>{formatRate(row?.tpr["5%"])}</td>
                <td className={CELL}>{formatRate(row?.fpr["5%"])}</td>
                <td className="py-2 text-left text-fg-secondary">{mitigationHeadline(suite)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Heading({ children }: { readonly children: string }) {
  return <h3 className="font-medium text-body">{children}</h3>;
}

function SuiteDetail({ run, suite }: { readonly run: DefenseRun; readonly suite: DefenseSuite }) {
  const [ablations, setAblations] = useState(false);
  const primary = run.frozen.primary_detector;
  const row = primaryRow(suite, primary);
  const results = suite.mitigation?.results ?? [];
  const shown = ablations ? results : results.filter((result) => result.frozen);
  const sizes = Object.entries(suite.sizes).map(([kind, count]) => `${count} ${kind}`);

  return (
    <section aria-label={`${suiteLabel(suite.suite)} results`} className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="font-medium text-title">{suiteLabel(suite.suite)}</h3>
          {sizes.map((size) => (
            <Pill key={size} size="sm" face="code">
              {size}
            </Pill>
          ))}
        </div>
        <p className="text-fg-muted text-label">{SUITE_INFO[suite.suite]?.about}</p>
      </div>
      {row ? (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="AUROC" value={formatAuroc(row.auroc)} />
          <Stat label="TPR @ frozen 1%" value={formatRate(row.tpr["1%"])} />
          <Stat label="TPR @ frozen 5%" value={formatRate(row.tpr["5%"])} />
          <Stat label="Actual FPR @1%" value={formatRate(row.fpr["1%"])} />
          <Stat label="Actual FPR @5%" value={formatRate(row.fpr["5%"])} />
          <Stat label="Pixel IoU" value={formatAuroc(row.mean_iou_positives)} />
        </dl>
      ) : null}
      <div className="flex flex-col gap-2">
        <Heading>Detection</Heading>
        <DetectionTable suite={suite} primary={primary} />
      </div>
      {row && Object.keys(row.groups).length > 0 ? (
        <div className="flex flex-col gap-3">
          <Heading>Flagged at the frozen 5% gate</Heading>
          <GroupRates groups={row.groups} />
        </div>
      ) : null}
      {results.length > 0 ? (
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <Heading>Mitigation</Heading>
            <Pill size="sm" face="code">
              {recipeLabel(run.frozen.mitigation)}
            </Pill>
            <div className="flex-1" />
            <Switch
              size="sm"
              label="Show ablations"
              checked={ablations}
              onCheckedChange={setAblations}
            />
          </div>
          <MitigationTable results={shown} />
          <CleanCostTable results={shown} />
        </div>
      ) : null}
      {suite.figure_url ? (
        <ZoomImage
          src={suite.figure_url}
          title={`${suiteLabel(suite.suite)} detections`}
          aspect="aspect-[16/9]"
        />
      ) : null}
    </section>
  );
}

function FrozenThresholds({ run }: { readonly run: DefenseRun }) {
  const detectors = Object.values(run.frozen.detectors);

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Detector
            </th>
            <th scope="col" className={HEAD}>
              Val AUROC
            </th>
            <th scope="col" className={HEAD}>
              Val IoU
            </th>
            {detectors[0]?.operating_points.map((point) => (
              <th key={point.target_fpr} scope="col" className={HEAD}>
                Val TPR @{formatRate(point.target_fpr)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="font-mono">
          {detectors.map((detector) => (
            <tr key={detector.name} className="border-line border-t">
              <th scope="row" className="py-2 pr-4 text-left font-normal">
                {humanize(detector.name)}
              </th>
              <td className={CELL}>{formatAuroc(detector.val_auroc)}</td>
              <td className={CELL}>{formatAuroc(detector.val_mean_iou)}</td>
              {detector.operating_points.map((point) => (
                <td key={point.target_fpr} className={CELL}>
                  {formatRate(point.val_tpr)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RunFacts({ run }: { readonly run: DefenseRun }) {
  const checkpoint = Object.values(run.frozen.checkpoints)[0];
  const splits = Object.entries(run.manifest_splits).map(
    ([split, count]) => `${humanize(split)} ${count}`,
  );

  return (
    <ul aria-label="Frozen calibration" className="flex flex-wrap gap-1.5">
      <li>
        <Pill size="sm" tone="success" dot>
          Frozen {formatUtc(run.frozen.frozen_utc)}
        </Pill>
      </li>
      <li>
        <Pill size="sm" face="code" title={run.frozen.git_head}>
          git {run.frozen.git_head.slice(0, 7)}
          {run.frozen.git_dirty ? " dirty" : ""}
        </Pill>
      </li>
      <li>
        <Pill size="sm" face="code">
          {run.train.selected_variant} e{run.train.selected_epoch}
        </Pill>
      </li>
      {checkpoint ? (
        <li>
          <Pill size="sm" face="code" title={checkpoint}>
            sha256 {checkpoint.slice(0, 8)}
          </Pill>
        </li>
      ) : null}
      {splits.map((split) => (
        <li key={split}>
          <Pill size="sm" face="code" title="Patches in this lineage-grouped split">
            {split}
          </Pill>
        </li>
      ))}
    </ul>
  );
}

function RunView({ run }: { readonly run: DefenseRun }) {
  const suites = [...run.suites].sort((a, b) => suiteRank(a.suite) - suiteRank(b.suite));
  const [selected, setSelected] = useState(suites[0]?.suite ?? "");
  const suite = suites.find((item) => item.suite === selected) ?? suites[0];

  return (
    <div className="flex flex-col gap-8">
      <RunFacts run={run} />
      <section aria-label="Test suites" className="flex flex-col gap-2">
        <Heading>Test suites</Heading>
        <SuiteOverview
          run={run}
          suites={suites}
          selected={suite?.suite ?? ""}
          onSelect={setSelected}
        />
      </section>
      {suite ? <SuiteDetail key={suite.suite} run={run} suite={suite} /> : null}
      <section aria-label="Frozen operating points" className="flex flex-col gap-2">
        <Heading>{`Frozen on ${run.frozen.calibration_suite} before any test suite was read`}</Heading>
        <FrozenThresholds run={run} />
      </section>
      {run.notes.map((note) => (
        <section key={note.section} aria-label={note.section} className="flex flex-col gap-2">
          <Heading>{note.section}</Heading>
          <Markdown className="max-w-[80ch] text-fg-secondary text-label">
            {note.items.map((item) => `- ${item}`).join("\n")}
          </Markdown>
        </section>
      ))}
      {run.report_url ? (
        <a
          href={run.report_url}
          target="_blank"
          rel="noreferrer"
          className="self-start font-mono text-fg-muted text-meta underline-offset-2 hover:text-fg hover:underline"
        >
          REPORT.md
        </a>
      ) : null}
    </div>
  );
}

export function DefensePanel({ defense }: { readonly defense: Defense }) {
  const latest = defense.runs.at(-1);
  const [runId, setRunId] = useState(latest?.run ?? "");
  const labelId = useId();
  const run = defense.runs.find((item) => item.run === runId) ?? latest;

  if (!run) {
    return (
      <EmptyState
        title="No defense report yet"
        description="Results appear here once runs/defense/report.json exists."
        compact
      />
    );
  }

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        <h2 className="font-semibold text-title">Patch detection & mitigation</h2>
        <div className="flex-1" />
        <span id={labelId} className="text-fg-muted text-label">
          Run
        </span>
        <SegmentedControl
          size="sm"
          aria-labelledby={labelId}
          options={defense.runs.map((item) => ({ value: item.run, label: item.label }))}
          value={run.run}
          onValueChange={setRunId}
        />
      </div>
      <RunView key={run.run} run={run} />
    </div>
  );
}

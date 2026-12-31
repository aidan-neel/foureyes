import { useState } from "react";
import { getDefense, getLiveDefenseStatus, getOperatingPoints } from "../../api/client";
import type { DefenseRun, LiveDefenseStatus } from "../../api/schema";
import type { SuiteRates } from "../../api/version-schema";
import { useResource } from "../../hooks/use-resource";
import { formatMs, formatRate } from "../../lib/format";
import { useIsPhone, useIsWide } from "../../lib/use-media";
import { ThemeButton } from "../shell";
import { Bar, Key } from "../ui/bars";
import { DotPlot } from "../ui/dot-plot";
import { Section } from "../ui/fields";
import { Loaded } from "../ui/status";
import { DataTable } from "../ui/table";
import { Conditions } from "./conditions";
import { DefenseReport } from "./defense-report";
import { FileList } from "./file-list";
import { falseRate, foundRate, TESTS, type VersionMetrics, versionMetrics } from "./metrics";
import { type ModelVersion, modelVersions } from "./versions";

type Metrics = ReadonlyMap<string, VersionMetrics>;

interface ModelsProps {
  readonly status: LiveDefenseStatus;
  readonly run: DefenseRun | null;
  readonly metrics: Metrics;
}

function RecallBar({ value }: { readonly value: number | undefined }) {
  if (value === undefined) return "–";
  return (
    <span className="flex items-center justify-end gap-3">
      <Bar value={value} color="var(--mark-good)" className="h-2 w-28 max-lg:w-16 max-md:hidden" />
      <span className="w-12 font-medium text-ink">{formatRate(value)}</span>
    </span>
  );
}

interface TestPlotProps {
  readonly title: string;
  readonly metrics: Metrics;
  readonly rate: (suite: SuiteRates | undefined) => number | undefined;
  readonly from: number;
  readonly to: number;
  readonly chosen: string;
  readonly onChoose: (id: string) => void;
}

function TestPlot({ title, metrics, rate, from, to, chosen, onChoose }: TestPlotProps) {
  const rows = TESTS.map(({ id, label }) => ({
    label,
    dots: [...metrics].flatMap(([key, { suites }]) => {
      const value = rate(suites[id]);
      return value === undefined ? [] : [{ key, value }];
    }),
  }));
  return (
    <Section
      title={title}
      action={
        <span className="flex gap-3">
          <Key color="var(--mark-good)">{chosen}</Key>
          <Key color="var(--faint)">Others</Key>
        </span>
      }
    >
      <DotPlot rows={rows} from={from} to={to} step={0.1} chosen={chosen} onChoose={onChoose} />
    </Section>
  );
}

const decimal = (value: number | undefined) => value?.toFixed(3) ?? "–";
const latency = (value: number | undefined) => (value === undefined ? "–" : formatMs(value));

function Models({ status, run, metrics }: ModelsProps) {
  const isPhone = useIsPhone();
  const isWide = useIsWide();
  const versions = modelVersions(status);
  const [chosen, setChosen] = useState(status.default_version ?? versions[0]?.id ?? "");
  const version = versions.find((item) => item.id === chosen) ?? versions[0];
  const row = ({ id, note, frozen }: ModelVersion) => {
    const { recall, auroc, iou, falseAlarms, latencyMs } = metrics.get(id) ?? {};
    const name = (
      <>
        {id}
        <span className="ml-2 font-normal text-dim max-md:hidden">{note}</span>
      </>
    );
    const shared = [
      <RecallBar key="recall" value={recall} />,
      formatRate(falseAlarms),
      latency(latencyMs),
    ];
    return {
      key: id,
      selected: id === version?.id,
      onSelect: () => setChosen(id),
      cells: isPhone ? [name, ...shared] : [name, ...shared, decimal(auroc), decimal(iou), frozen],
    };
  };
  const files = (
    <Section title={`${version?.name ?? ""} files`}>
      <div key={version?.id} className="fade-in">
        <FileList files={version?.files ?? []} />
      </div>
    </Section>
  );
  const head = ["Version", "Recall", isPhone ? "False" : "False alarms", "Latency"];
  const plot = { metrics, chosen: version?.id ?? "", onChoose: setChosen };

  return (
    <div className="flex h-full">
      <section aria-label="Models" className="flex min-w-0 flex-1 flex-col overflow-y-auto">
        <header className="flex h-11 shrink-0 items-center justify-between border-b border-line px-4 max-md:h-13 max-md:pr-2 max-md:pl-5">
          <h1 className="text-title font-semibold max-md:text-[17px]">Models</h1>
          <ThemeButton className="md:hidden" />
        </header>
        <div className="flex flex-col max-md:px-5 max-md:pb-6">
          <Section title="Validation">
            <DataTable
              label="Versions"
              head={isPhone ? head : [...head, "AUROC", "Mask IoU", "Frozen"]}
              rows={versions.map(row)}
            />
          </Section>
          <div className="grid border-line lg:grid-cols-2 lg:divide-x lg:divide-line lg:border-b lg:*:border-b-0">
            <TestPlot title="Recall by test" rate={foundRate} from={0.6} to={1} {...plot} />
            <TestPlot title="False alarms by test" rate={falseRate} from={0} to={0.3} {...plot} />
          </div>
          <Conditions version={plot.chosen} suites={metrics.get(plot.chosen)?.suites ?? {}} />
          {isWide ? null : files}
          {run ? <DefenseReport run={run} /> : null}
        </div>
      </section>
      {isWide ? (
        <aside
          aria-label="Files"
          className="w-[328px] shrink-0 overflow-y-auto border-l border-line"
        >
          {files}
        </aside>
      ) : null}
    </div>
  );
}

const loadModels = async () => {
  const [status, defense] = await Promise.all([getLiveDefenseStatus(), getDefense()]);
  const loaded = await Promise.all(
    modelVersions(status).map(async ({ id, files }) => {
      const file = files.find(({ filename }) => filename.endsWith(".json"));
      const points = file ? await getOperatingPoints(file.url).catch(() => null) : null;
      return points ? ([[id, versionMetrics(points)]] as const) : [];
    }),
  );
  return { status, run: defense.runs.at(-1) ?? null, metrics: new Map(loaded.flat()) };
};

export function ModelsView() {
  const { state, reload } = useResource(loadModels);
  return (
    <Loaded state={state} label="models" onRetry={() => void reload()}>
      {(data) => <Models {...data} />}
    </Loaded>
  );
}

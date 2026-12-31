import { getDefense, getLiveDefenseStatus, getOperatingPoints } from "../../api/client";
import type { DefenseRun, LiveDefenseStatus } from "../../api/schema";
import type { SuiteRates } from "../../api/version-schema";
import { useResource } from "../../hooks/use-resource";
import { formatMs, formatRate } from "../../lib/format";
import { useOpenVersion, versionHref } from "../../lib/route";
import { useIsPhone } from "../../lib/use-media";
import { ThemeButton } from "../shell";
import { Bar, Key } from "../ui/bars";
import { DotPlot } from "../ui/dot-plot";
import { Card, Stat } from "../ui/fields";
import { Loaded } from "../ui/status";
import { DataTable } from "../ui/table";
import { TopBar, titleClass } from "../ui/top-bar";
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
      <span className="w-12 text-ink">{formatRate(value)}</span>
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
    <Card
      title={title}
      action={
        <span className="flex gap-3">
          <Key color="var(--mark-good)">{chosen}</Key>
          <Key color="var(--faint)">Others</Key>
        </span>
      }
    >
      <DotPlot rows={rows} from={from} to={to} step={0.1} chosen={chosen} onChoose={onChoose} />
    </Card>
  );
}

const decimal = (value: number | undefined) => value?.toFixed(3) ?? "–";
const latency = (value: number | undefined) => (value === undefined ? "–" : formatMs(value));

interface SummaryProps {
  readonly version: ModelVersion;
  readonly metrics: VersionMetrics | undefined;
  readonly isDefault: boolean;
}

function Summary({ version, metrics, isDefault }: SummaryProps) {
  const { recall, falseAlarms, latencyMs, auroc, iou } = metrics ?? {};
  return (
    <section aria-label={version.name} className="card">
      <div className="flex items-center gap-2.5 px-4 pt-3.5">
        <h2 className="text-[16px] leading-[22px] font-medium">{version.name}</h2>
        {isDefault ? (
          <span className="rounded-[5px] bg-active px-1.5 text-small leading-[18px] text-soft">
            Default
          </span>
        ) : null}
        <span className="text-dim">{version.note}</span>
        <span className="ml-auto text-dim">{version.frozen}</span>
      </div>
      <dl
        key={version.id}
        className="fade-in grid grid-cols-5 gap-4 px-4 pt-4 pb-4 max-md:grid-cols-3"
      >
        <Stat label="Recall">{formatRate(recall)}</Stat>
        <Stat label="False alarms">{formatRate(falseAlarms)}</Stat>
        <Stat label="Latency">{latency(latencyMs)}</Stat>
        <Stat label="AUROC">{decimal(auroc)}</Stat>
        <Stat label="Mask IoU">{decimal(iou)}</Stat>
      </dl>
      <div className="border-t border-line px-4">
        <FileList files={version.files} />
      </div>
    </section>
  );
}

function Models({ status, run, metrics }: ModelsProps) {
  const isPhone = useIsPhone();
  const versions = modelVersions(status);
  const wanted = useOpenVersion() ?? status.default_version;
  const version = versions.find((item) => item.id === wanted) ?? versions[0];
  const choose = (id: string) => window.location.replace(versionHref(id));
  const row = ({ id, note, frozen }: ModelVersion) => {
    const { recall, auroc, iou, falseAlarms, latencyMs } = metrics.get(id) ?? {};
    const name = (
      <>
        {id}
        <span className="ml-2 text-dim max-md:hidden">{note}</span>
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
      onSelect: () => choose(id),
      cells: isPhone ? [name, ...shared] : [name, ...shared, decimal(auroc), decimal(iou), frozen],
    };
  };
  const head = ["Version", "Recall", isPhone ? "False" : "False alarms", "Latency"];
  const plot = { metrics, chosen: version?.id ?? "", onChoose: choose };

  return (
    <section aria-label="Models" className="flex h-full flex-col">
      <TopBar
        title={<h1 className={titleClass}>Models</h1>}
        detail={`${versions.length} detectors`}
      >
        <ThemeButton className="md:hidden" />
      </TopBar>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-[1080px] flex-col gap-3 px-4 pt-2 pb-8">
          {version ? (
            <Summary
              version={version}
              metrics={metrics.get(version.id)}
              isDefault={version.id === status.default_version}
            />
          ) : null}
          <div className="grid gap-3 lg:grid-cols-2">
            <TestPlot title="Recall" rate={foundRate} from={0.6} to={1} {...plot} />
            <TestPlot title="False alarms" rate={falseRate} from={0} to={0.3} {...plot} />
          </div>
          <Card title="Versions">
            <DataTable
              label="Versions"
              head={isPhone ? head : [...head, "AUROC", "Mask IoU", "Frozen"]}
              rows={versions.map(row)}
            />
          </Card>
          <Conditions version={plot.chosen} suites={metrics.get(plot.chosen)?.suites ?? {}} />
          {run ? <DefenseReport run={run} /> : null}
        </div>
      </div>
    </section>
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

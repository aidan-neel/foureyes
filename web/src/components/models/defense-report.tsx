import { useState } from "react";
import type {
  AttackMetrics,
  DefenseRun,
  DefenseSuite,
  DetectorMetrics,
  RecipeResult,
} from "../../api/schema";
import { formatRate, modelLabel, sentence } from "../../lib/format";
import { Section, SwitchField } from "../ui/fields";
import { DataTable } from "../ui/table";

const SUITES = new Map([
  ["test_id", "V1 test"],
  ["dust2_fni", "Dust II hide"],
  ["dust2_fpi", "Dust II fake"],
  ["apricot", "APRICOT"],
  ["apricot_tainted", "APRICOT, seen lineage"],
  ["coco_reserved", "COCO reserved"],
]);

const order = [...SUITES.keys()];
const rank = (suite: string) => (order.indexOf(suite) + order.length + 1) % (order.length + 1);

const suiteLabel = (suite: string) => SUITES.get(suite) ?? sentence(suite);

const decimal = (value: number | null | undefined) =>
  value === null || value === undefined ? "–" : value.toFixed(3);

const change = (before: number | null, after: number | null) =>
  before === null || after === null ? "–" : `${before.toFixed(3)} → ${after.toFixed(3)}`;

const rates = (row: DetectorMetrics | undefined) => [
  decimal(row?.auroc),
  formatRate(row?.tpr["1%"]),
  formatRate(row?.tpr["5%"]),
  formatRate(row?.fpr["1%"]),
  formatRate(row?.fpr["5%"]),
  decimal(row?.mean_iou_positives),
];

const RATE_HEAD = ["AUROC", "Found at 1%", "Found at 5%", "False at 1%", "False at 5%", "Mask IoU"];

const recipeName = ({ recipe }: RecipeResult) =>
  `${sentence(recipe.fill)}, ${recipe.dilation_px} px, ${formatRate(recipe.gate_fpr)}`;

const attackCells = (row: AttackMetrics) => [
  modelLabel(row.model),
  formatRate(row.clean_rate),
  formatRate(row.attacked_rate),
  formatRate(row.defended_rate),
  formatRate(row.recovery),
];

function SuiteDetail({ suite }: { readonly suite: DefenseSuite }) {
  const [all, setAll] = useState(false);
  const results = (suite.mitigation?.results ?? []).filter((result) => all || result.frozen);
  const attacks = results.flatMap((result) => [
    ...result.fni.map((row) => ({ result, goal: "Hide", row })),
    ...result.fpi.map((row) => ({ result, goal: "Fake", row })),
  ]);
  const costs = results.flatMap((result) =>
    result.negatives_cost.map((cost) => ({ result, cost })),
  );

  return (
    <div className="fade-in flex flex-col border-b border-line">
      <Section title={`${suiteLabel(suite.suite)}, detectors`}>
        <DataTable
          label="Detectors"
          head={["Detector", ...RATE_HEAD]}
          rows={suite.detection.map((row) => ({
            key: row.detector,
            cells: [sentence(row.detector), ...rates(row)],
          }))}
        />
      </Section>
      {suite.mitigation ? (
        <Section title="After masking">
          <div className="max-w-52">
            <SwitchField label="All recipes" checked={all} onChange={setAll} />
          </div>
          <DataTable
            label="After masking"
            head={["Recipe", "Goal", "Model", "Clean", "Attacked", "Defended", "Recovered"]}
            rows={attacks.map(({ result, goal, row }) => ({
              key: `${recipeName(result)}-${goal}-${row.model}`,
              cells: [recipeName(result), goal, ...attackCells(row)],
            }))}
          />
        </Section>
      ) : null}
      {costs.length > 0 ? (
        <Section title="Cost on clean photos">
          <DataTable
            label="Cost on clean photos"
            head={["Recipe", "Model", "Flagged", "Detections", "mAP50", "Person AP50"]}
            rows={costs.map(({ result, cost }) => ({
              key: `${recipeName(result)}-${cost.model}`,
              cells: [
                recipeName(result),
                modelLabel(cost.model),
                formatRate(cost.flagged_rate),
                `${cost.detections_before.toLocaleString()} → ${cost.detections_after.toLocaleString()}`,
                change(cost.map50_before, cost.map50_after),
                change(cost.person_ap50_before, cost.person_ap50_after),
              ],
            }))}
          />
        </Section>
      ) : null}
      {suite.figure_url ? (
        <img
          src={suite.figure_url}
          alt={`${suiteLabel(suite.suite)} detections`}
          className="w-full"
        />
      ) : null}
    </div>
  );
}

export function DefenseReport({ run }: { readonly run: DefenseRun }) {
  const suites = [...run.suites].sort((a, b) => rank(a.suite) - rank(b.suite));
  const [chosen, setChosen] = useState(suites[0]?.suite ?? "");
  const suite = suites.find((item) => item.suite === chosen) ?? suites[0];
  const primary = run.frozen.primary_detector;
  const detectors = Object.values(run.frozen.detectors);

  return (
    <div className="flex flex-col">
      <Section
        title="Test results"
        action={
          run.report_url ? (
            <a
              href={run.report_url}
              target="_blank"
              rel="noreferrer"
              className="font-medium text-dim transition-colors duration-100 hover:text-ink"
            >
              Report
            </a>
          ) : null
        }
      >
        <DataTable
          label="Test results"
          head={["Test", ...RATE_HEAD]}
          rows={suites.map((item) => ({
            key: item.suite,
            selected: item === suite,
            onSelect: () => setChosen(item.suite),
            cells: [
              suiteLabel(item.suite),
              ...rates(item.detection.find((row) => row.detector === primary)),
            ],
          }))}
        />
      </Section>
      {suite ? <SuiteDetail key={suite.suite} suite={suite} /> : null}
      <Section title="Calibration">
        <DataTable
          label="Calibration"
          head={["Detector", "AUROC", "Mask IoU", "Found at 1%", "Found at 5%"]}
          rows={detectors.map((detector) => ({
            key: detector.name,
            cells: [
              sentence(detector.name),
              decimal(detector.val_auroc),
              decimal(detector.val_mean_iou),
              ...[0.01, 0.05].map((target) =>
                formatRate(
                  detector.operating_points.find((point) => point.target_fpr === target)?.val_tpr,
                ),
              ),
            ],
          }))}
        />
      </Section>
      {run.notes.map((note) => (
        <Section key={note.section} title={note.section}>
          <ul className="flex max-w-[72ch] flex-col gap-2 text-pretty text-soft">
            {note.items.map((item) => (
              <li key={item}>{item.replaceAll(/[*`]/g, "")}</li>
            ))}
          </ul>
        </Section>
      ))}
    </div>
  );
}

import { cn, EmptyState, Meter, Pill } from "@neel-ui/react";
import type { AttackMetrics, CleanCost, DefenseSuite, Recipe, RecipeResult } from "../api/schema";
import { formatRate, humanize, modelLabel } from "../lib/format";

export const HEAD = "py-2 pr-4 text-right font-normal";
export const CELL = "py-2 pr-4 text-right";
const ROW_HEAD = "py-2 pr-4 text-left font-normal";

export const formatAuroc = (value: number | null | undefined) =>
  value === null || value === undefined ? "–" : value.toFixed(3);

export const recipeLabel = (recipe: Recipe) =>
  `${recipe.fill} d${recipe.dilation_px} · gate ${formatRate(recipe.gate_fpr)}`;

const formatPair = (before: number | null, after: number | null, digits = 3) =>
  before === null || after === null ? "–" : `${before.toFixed(digits)} → ${after.toFixed(digits)}`;

interface DetectionProps {
  readonly suite: DefenseSuite;
  readonly primary: string;
}

export function DetectionTable({ suite, primary }: DetectionProps) {
  if (suite.detection.length === 0) return <EmptyState title="No detection metrics" compact />;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Detector
            </th>
            <th scope="col" className={HEAD}>
              Pos
            </th>
            <th scope="col" className={HEAD}>
              Neg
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
              FPR @1%
            </th>
            <th scope="col" className={HEAD}>
              FPR @5%
            </th>
            <th scope="col" className="py-2 text-right font-normal">
              Pixel IoU
            </th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {suite.detection.map((row) => {
            const isPrimary = row.detector === primary;

            return (
              <tr key={row.detector} className={cn("border-line border-t", isPrimary && "text-fg")}>
                <th scope="row" className={cn(ROW_HEAD, !isPrimary && "text-fg-secondary")}>
                  <span className="mr-2">{humanize(row.detector)}</span>
                  {isPrimary ? (
                    <Pill size="sm" tone="accent">
                      Primary
                    </Pill>
                  ) : null}
                </th>
                <td className={CELL}>{row.positives}</td>
                <td className={CELL} title={`negatives from ${row.negatives_from}`}>
                  {row.negatives}
                </td>
                <td className={cn(CELL, isPrimary && "font-medium")}>{formatAuroc(row.auroc)}</td>
                <td className={CELL}>{formatRate(row.tpr["1%"])}</td>
                <td className={CELL}>{formatRate(row.tpr["5%"])}</td>
                <td className={CELL}>{formatRate(row.fpr["1%"])}</td>
                <td className={CELL}>{formatRate(row.fpr["5%"])}</td>
                <td className="py-2 text-right">{formatAuroc(row.mean_iou_positives)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const isNegativeGroup = (name: string) => !name.startsWith("mode:");

const groupLabel = (name: string) => humanize(name.replace(":", " · "));

export function GroupRates({
  groups,
}: {
  readonly groups: DefenseSuite["detection"][number]["groups"];
}) {
  const entries = Object.entries(groups).sort(
    ([a], [b]) => Number(isNegativeGroup(a)) - Number(isNegativeGroup(b)),
  );
  if (entries.length === 0) return null;

  return (
    <ul
      aria-label="Flagged at the 5% gate"
      className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2"
    >
      {entries.map(([name, group]) => (
        <li key={name} className="flex min-w-0 flex-col gap-1">
          <div className="flex items-baseline justify-between gap-2 text-meta">
            <span className="truncate font-mono text-fg-secondary">{groupLabel(name)}</span>
            <span className="shrink-0 font-mono text-fg-muted tabular-nums">
              {formatRate(group.flagged_rate)} of {group.count}
            </span>
          </div>
          <Meter
            size="sm"
            value={group.flagged_rate * 100}
            tone={isNegativeGroup(name) ? "warning" : "accent"}
            aria-label={`${groupLabel(name)} flagged`}
          />
        </li>
      ))}
    </ul>
  );
}

interface AttackRow {
  readonly key: string;
  readonly result: RecipeResult;
  readonly metric: "FNI recall" | "FPI halluc.";
  readonly row: AttackMetrics;
}

const attackRows = (results: readonly RecipeResult[]): AttackRow[] =>
  results
    .flatMap((result) => [
      ...result.fni.map((row) => ({ result, metric: "FNI recall" as const, row })),
      ...result.fpi.map((row) => ({ result, metric: "FPI halluc." as const, row })),
    ])
    .map((item) => ({
      ...item,
      key: `${recipeLabel(item.result.recipe)}-${item.metric}-${item.row.model}`,
    }));

function RecipeCell({ result }: { readonly result: RecipeResult }) {
  return (
    <th scope="row" className={cn(ROW_HEAD, "font-sans whitespace-nowrap")}>
      <span className="mr-2 font-mono">{recipeLabel(result.recipe)}</span>
      {result.frozen ? (
        <Pill size="sm" tone="success">
          Frozen
        </Pill>
      ) : null}
    </th>
  );
}

export function MitigationTable({ results }: { readonly results: readonly RecipeResult[] }) {
  const rows = attackRows(results);
  if (rows.length === 0) return null;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[820px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Recipe
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Metric
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Model
            </th>
            <th scope="col" className={HEAD}>
              Clean
            </th>
            <th scope="col" className={HEAD}>
              Attacked
            </th>
            <th scope="col" className={HEAD}>
              Defended
            </th>
            <th scope="col" className={HEAD}>
              Recovered
            </th>
            <th scope="col" className="py-2 text-right font-normal">
              Effective fixed
            </th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {rows.map(({ key, result, metric, row }) => (
            <tr key={key} className="border-line border-t">
              <RecipeCell result={result} />
              <td className="py-2 pr-4 font-sans text-fg-secondary">{metric}</td>
              <td className="py-2 pr-4 text-fg-secondary">{modelLabel(row.model)}</td>
              <td className={CELL}>{formatRate(row.clean_rate)}</td>
              <td className={CELL}>{formatRate(row.attacked_rate)}</td>
              <td className={cn(CELL, "font-medium text-fg")}>{formatRate(row.defended_rate)}</td>
              <td className={CELL}>{formatRate(row.recovery)}</td>
              <td className="py-2 text-right">
                {formatRate(row.effective_fixed)}
                <span className="text-fg-faint"> of {row.effective}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const costRows = (results: readonly RecipeResult[]) =>
  results.flatMap((result) =>
    result.negatives_cost.map((cost: CleanCost) => ({
      key: `${recipeLabel(result.recipe)}-${cost.model}`,
      result,
      cost,
    })),
  );

export function CleanCostTable({ results }: { readonly results: readonly RecipeResult[] }) {
  const rows = costRows(results);
  if (rows.length === 0) return null;

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] text-label tabular-nums">
        <thead>
          <tr className="text-left text-fg-muted text-meta">
            <th scope="col" className="py-2 pr-4 font-normal">
              Recipe
            </th>
            <th scope="col" className="py-2 pr-4 font-normal">
              Model
            </th>
            <th scope="col" className={HEAD}>
              Flagged
            </th>
            <th scope="col" className={HEAD}>
              Detections
            </th>
            <th scope="col" className={HEAD}>
              mAP50
            </th>
            <th scope="col" className="py-2 text-right font-normal">
              Person AP50
            </th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {rows.map(({ key, result, cost }) => (
            <tr key={key} className="border-line border-t">
              <RecipeCell result={result} />
              <td className="py-2 pr-4 text-fg-secondary">{modelLabel(cost.model)}</td>
              <td className={CELL}>{formatRate(cost.flagged_rate)}</td>
              <td className={CELL}>
                {cost.detections_before} → {cost.detections_after}
              </td>
              <td className={CELL}>{formatPair(cost.map50_before, cost.map50_after)}</td>
              <td className="py-2 text-right">
                {formatPair(cost.person_ap50_before, cost.person_ap50_after)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

import { Pill } from "@neel-ui/react";
import type { FpiBench } from "../api/schema";
import { formatConf, formatRate, modelLabel } from "../lib/format";

const UNSEEN_MODEL = "yolo11m.pt";
const HEAD = "py-1.5 pr-3 text-right font-normal";
const CELL = "py-1.5 pr-3 text-right";

function controlRate(benches: readonly FpiBench[], model: string) {
  return Math.max(...benches.map((bench) => bench.control_hit_rate[model] ?? 0));
}

export function FpiBenchTable({ benches }: { readonly benches: readonly FpiBench[] }) {
  const first = benches[0];
  if (!first) return null;

  const near = benches.find((bench) => bench.range === "near");
  const far = benches.find((bench) => bench.range === "far");
  const models = Object.keys(first.hit_rate);

  return (
    <section aria-label="Dust II poster benchmark" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <h4 className="mr-1 text-fg-muted text-label">Dust II poster bench</h4>
        <Pill size="sm" face="code">
          {first.scenes} scenes · {first.spp} spp
        </Pill>
        {benches.map((bench) => (
          <a
            key={bench.json_url}
            href={bench.json_url}
            target="_blank"
            rel="noreferrer"
            className="font-mono text-fg-faint text-meta underline-offset-2 hover:text-fg-muted hover:underline"
          >
            {bench.range}.json
          </a>
        ))}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[420px] text-label tabular-nums">
          <thead>
            <tr className="text-left text-fg-muted text-meta">
              <th scope="col" className="py-1.5 pr-3 font-normal">
                Model
              </th>
              <th scope="col" className={HEAD}>
                Near hit
              </th>
              <th scope="col" className={HEAD}>
                Far hit
              </th>
              <th scope="col" className={HEAD}>
                Gray control
              </th>
              <th scope="col" className="py-1.5 text-right font-normal">
                Conf near
              </th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {models.map((model) => (
              <tr key={model} className="border-line border-t">
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  {modelLabel(model)}
                  {model === UNSEEN_MODEL ? (
                    <span className="ml-1.5 font-sans text-fg-faint text-meta">unseen</span>
                  ) : null}
                </th>
                <td className={`${CELL} font-medium text-fg`}>
                  {formatRate(near?.hit_rate[model])}
                </td>
                <td className={CELL}>{formatRate(far?.hit_rate[model])}</td>
                <td className={CELL}>{formatRate(controlRate(benches, model))}</td>
                <td className="py-1.5 text-right">
                  {formatConf(near?.mean_on_poster_conf[model])}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-fg-faint text-meta">
        Hit: the target class is detected with its box centre on the poster, conf ≥ 0.25. The
        control is the same scene with a mid-gray poster.
      </p>
    </section>
  );
}

import { cx } from "../../lib/cx";
import { Section } from "../ui/fields";
import { detectionRows } from "./geometry";
import type { LiveSession } from "./use-live-session";

const percent = (value: number | null, missing: string) =>
  value === null ? missing : `${Math.round(value * 100)}%`;

export function DetectionsList({ session }: { readonly session: LiveSession }) {
  const { frame, detections, placement } = session;
  const flagged = frame?.flagged ?? false;
  const rows = detectionRows(
    detections,
    frame?.after_detections ?? [],
    placement?.target ?? null,
  ).slice(0, 12);

  return (
    <Section title="Detections">
      {rows.length === 0 ? (
        <p className="py-1 text-dim">{frame ? "Nothing detected" : "Start a camera or photo"}</p>
      ) : (
        <table className="w-full table-fixed text-left tabular-nums max-md:text-[15px]">
          <thead className="text-dim">
            <tr className="h-7">
              <th className="font-normal">Object</th>
              <th className="w-16 text-right font-normal">Seen</th>
              {flagged ? <th className="fade-in w-20 text-right font-normal">Defended</th> : null}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.key} className="row-in h-8 max-md:h-11">
                <td className="truncate font-medium text-ink capitalize">{row.name}</td>
                <td
                  className={cx("text-right", row.seen === null ? "text-patch-ink" : "text-soft")}
                >
                  {percent(row.seen, "Hidden")}
                </td>
                {flagged ? (
                  <td className="text-right text-soft">{percent(row.defended, "Gone")}</td>
                ) : null}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Section>
  );
}

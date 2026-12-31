import { classColor } from "../../lib/class-color";
import { formatPercent } from "../../lib/format";
import { useCalm } from "../../lib/use-calm";
import { Bar, Key } from "../ui/bars";
import { Section } from "../ui/fields";
import { detectionRows } from "./geometry";
import type { LiveSession } from "./use-live-session";

/** Confidence in each object, before and after the patch is masked. */
export function DetectionsList({ session }: { readonly session: LiveSession }) {
  const { frame, detections } = useCalm(session);
  const flagged = frame?.flagged ?? false;
  const rows = detectionRows(detections, frame?.after_detections ?? []).slice(0, 12);

  return (
    <Section
      title="Detections"
      action={
        flagged ? (
          <Key color="var(--mark-good)">Defended</Key>
        ) : (
          <span className="text-small text-dim tabular-nums">{rows.length || ""}</span>
        )
      }
    >
      {rows.length === 0 ? (
        <p className="py-2.5 text-dim">Nothing detected</p>
      ) : (
        <ul className="flex flex-col gap-2 py-3">
          {rows.map(({ key, name, seen, defended }) => (
            <li
              key={key}
              className="grid grid-cols-[92px_1fr_auto] items-center gap-3 max-lg:md:grid-cols-[84px_1fr_auto] max-lg:md:gap-2 tabular-nums touch:text-[15px]"
            >
              <span className="flex min-w-0 items-center gap-2 text-ink capitalize">
                <span
                  className="size-2 shrink-0 rounded-[2px]"
                  style={{ backgroundColor: classColor(name) }}
                />
                <span className="truncate">{name}</span>
              </span>
              <span className="flex flex-col gap-0.5">
                <Bar value={seen} color={classColor(name)} />
                {flagged ? <Bar value={defended} color="var(--mark-good)" /> : null}
              </span>
              <span className="flex w-19 touch:w-23 justify-end gap-1.5 text-right text-soft">
                {seen === null ? (
                  <span className="font-medium text-patch-ink">Hidden</span>
                ) : (
                  formatPercent(seen)
                )}
                {flagged ? (
                  <span className="w-8 touch:w-9 font-medium text-ink">
                    {formatPercent(defended)}
                  </span>
                ) : null}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

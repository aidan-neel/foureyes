import type { ReactNode } from "react";
import { formatMs, formatSigned } from "../../lib/format";
import { useCalm } from "../../lib/use-calm";
import { TimeChart } from "../ui/time-chart";
import { HISTORY_LENGTH } from "./options";
import type { LiveSession } from "./use-live-session";

interface ChartProps {
  readonly session: LiveSession;
}

function ChartHead({ title, children }: { readonly title: string; readonly children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <h2 className="font-semibold text-ink">{title}</h2>
      <span className="text-title font-semibold text-ink tabular-nums">{children}</span>
    </div>
  );
}

const signed = (value: number) => formatSigned(value, 1);

export function ScoreChart({ session }: ChartProps) {
  const { frame } = useCalm(session);
  const { history } = session;
  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <ChartHead title="Patch score">{frame ? signed(frame.score) : ""}</ChartHead>
      <TimeChart
        label="Patch score"
        values={history.map(({ score }) => score)}
        slots={HISTORY_LENGTH}
        format={signed}
        {...(frame ? { limit: frame.threshold } : {})}
        color="var(--mark-good)"
        overColor="var(--mark-patch)"
        className="flex-1"
      />
    </section>
  );
}

export function LatencyChart({ session }: ChartProps) {
  const { frame } = useCalm(session);
  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <ChartHead title="Latency">{frame ? formatMs(frame.latency_ms) : ""}</ChartHead>
      <TimeChart
        label="Latency"
        values={session.history.map(({ latency }) => latency)}
        slots={HISTORY_LENGTH}
        format={formatMs}
        floor={0}
        color="var(--mark-person)"
        className="flex-1"
      />
    </section>
  );
}

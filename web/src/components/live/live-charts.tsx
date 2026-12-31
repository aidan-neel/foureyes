import type { ReactNode } from "react";
import { formatMs, formatSigned } from "../../lib/format";
import { useCalm } from "../../lib/use-calm";
import { Stat } from "../ui/fields";
import { TimeChart } from "../ui/time-chart";
import { HISTORY_LENGTH } from "./options";
import type { LiveSession } from "./use-live-session";

interface ChartProps {
  readonly session: LiveSession;
}

interface FrameProps {
  readonly stats: ReactNode;
  readonly children: ReactNode;
}

function ChartCard({ stats, children }: FrameProps) {
  return (
    <section className="card flex min-h-0 min-w-0 flex-1 flex-col gap-1 pt-3 pr-2 pb-2 pl-4">
      <dl className="flex gap-8">{stats}</dl>
      {children}
    </section>
  );
}

const signed = (value: number) => formatSigned(value, 1);

export function ScoreChart({ session }: ChartProps) {
  const { frame } = useCalm(session);
  const { history } = session;
  return (
    <ChartCard
      stats={
        <>
          <Stat label="Patch score">{frame ? signed(frame.score) : "–"}</Stat>
          <Stat label="Limit">{frame ? signed(frame.threshold) : "–"}</Stat>
        </>
      }
    >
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
    </ChartCard>
  );
}

export function LatencyChart({ session }: ChartProps) {
  const { frame, frameGap } = useCalm(session);
  return (
    <ChartCard
      stats={
        <>
          <Stat label="Latency">{frame ? formatMs(frame.latency_ms) : "–"}</Stat>
          <Stat label="FPS">{frameGap ? Math.round(1000 / frameGap) : "–"}</Stat>
        </>
      }
    >
      <TimeChart
        label="Latency"
        values={session.history.map(({ latency }) => latency)}
        slots={HISTORY_LENGTH}
        format={formatMs}
        floor={0}
        color="var(--mark-person)"
        className="flex-1"
      />
    </ChartCard>
  );
}

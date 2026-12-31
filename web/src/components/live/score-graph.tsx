import type { LiveFrameResponse } from "../../api/schema";
import { formatSigned } from "../../lib/format";
import { Section } from "../ui/fields";
import type { ScoreSample } from "./options";

const HEIGHT = 48;
const PADDING = 6;
const SLOTS = 59;

interface ScoreGraphProps {
  readonly frame: LiveFrameResponse;
  readonly history: readonly ScoreSample[];
}

export function ScoreGraph({ frame, history }: ScoreGraphProps) {
  const scores = history.map((sample) => sample.score);
  const high = Math.max(frame.threshold, ...scores);
  const low = Math.min(frame.threshold, ...scores);
  const range = Math.max(high - low, 1);
  const y = (score: number) => PADDING + ((high - score) / range) * (HEIGHT - 2 * PADDING);
  const x = (index: number) => ((SLOTS - (history.length - 1 - index)) / SLOTS) * 100;
  const path = history
    .map((sample, index) => `${index === 0 ? "M" : "L"}${x(index)},${y(sample.score)}`)
    .join(" ");
  const color = frame.flagged ? "text-patch" : "text-dim";

  return (
    <Section
      title="Patch score"
      action={
        <span className="font-medium text-ink tabular-nums max-md:text-[15px]">
          {formatSigned(frame.score, 1)}
        </span>
      }
    >
      <svg
        role="img"
        viewBox={`0 0 100 ${HEIGHT}`}
        preserveAspectRatio="none"
        className={`h-12 w-full overflow-visible transition-colors duration-200 ${color}`}
      >
        <title>{`Score ${formatSigned(frame.score, 1)}, limit ${formatSigned(frame.threshold, 1)}`}</title>
        <line
          x2="100"
          y1={y(frame.threshold)}
          y2={y(frame.threshold)}
          className="stroke-faint"
          strokeDasharray="3 3"
          vectorEffect="non-scaling-stroke"
        />
        {history.length > 1 ? (
          <path
            d={path}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
        ) : null}
      </svg>
      <p className="flex justify-between text-dim tabular-nums">
        <span>Limit</span>
        {formatSigned(frame.threshold, 1)}
      </p>
    </Section>
  );
}

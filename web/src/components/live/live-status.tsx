import { cx } from "../../lib/cx";
import { formatMs, formatRate, formatSigned } from "../../lib/format";
import { useCalm } from "../../lib/use-calm";
import { Spinner } from "../ui/status";
import type { LiveSession } from "./use-live-session";

function statusText({ source, frame, failure }: LiveSession) {
  if (failure) return "Reconnecting";
  if (source === "none") return "Live";
  if (!frame) return "Loading detector";
  if (frame.flagged) return "Patch found";
  return frame.track_state === "tentative" ? "Checking" : "No patch";
}

export function LiveStatus({ session }: { readonly session: LiveSession }) {
  const text = statusText(session);
  const found = session.frame?.flagged && !session.failure;
  return (
    <p
      role="status"
      title={session.failure ?? undefined}
      className={cx(
        "flex min-w-0 items-center gap-2 text-title font-semibold max-md:text-[17px]",
        found && "text-patch-ink",
      )}
    >
      {session.source === "none" ? null : !session.frame && !session.failure ? (
        <Spinner small />
      ) : (
        <span
          key={found ? "found" : "clear"}
          aria-hidden="true"
          className={cx(
            "patch-in mx-[3px] size-2 shrink-0 rounded-full transition-colors duration-200",
            found ? "bg-patch" : session.failure ? "bg-danger" : "bg-brand",
          )}
        />
      )}
      <span key={text} className="fade-in truncate">
        {text}
      </span>
    </p>
  );
}

function Metric({ label, value }: { readonly label: string; readonly value: string }) {
  return (
    <span className="flex items-baseline gap-1.5">
      <span className="text-dim">{label}</span>
      <span className="font-semibold text-ink">{value}</span>
    </span>
  );
}

export function LiveSpeed({ session }: { readonly session: LiveSession }) {
  const { frame, frameGap } = useCalm(session);
  if (!frame) return null;
  return (
    <p className="flex gap-3 whitespace-nowrap text-dim tabular-nums">
      {frameGap ? <span>{Math.round(1000 / frameGap)} FPS</span> : null}
      <span>{formatMs(frame.latency_ms)}</span>
    </p>
  );
}

export function LiveMetrics({ session }: { readonly session: LiveSession }) {
  const { frame, frameGap, detections } = useCalm(session);
  if (!frame) return null;
  return (
    <p className="fade-in flex gap-5 whitespace-nowrap tabular-nums max-xl:gap-3">
      {frameGap ? <Metric label="FPS" value={`${Math.round(1000 / frameGap)}`} /> : null}
      <Metric label="Objects" value={`${detections.length}`} />
      <Metric label="Masked" value={formatRate(frame.mask_frac)} />
      <Metric label="Limit" value={formatSigned(frame.threshold, 1)} />
    </p>
  );
}

import { cx } from "../../lib/cx";
import { formatMs, formatSigned } from "../../lib/format";
import { useCalm } from "../../lib/use-calm";
import { Spinner } from "../ui/status";
import { titleClass } from "../ui/top-bar";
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
      className="flex shrink-0 items-center gap-2"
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
      <span key={text} className={cx("fade-in", titleClass, found && "text-patch-ink")}>
        {text}
      </span>
    </p>
  );
}

export function LiveMetrics({ session }: { readonly session: LiveSession }) {
  const { frame, frameGap } = useCalm(session);
  if (!frame) return null;
  return (
    <span className="fade-in flex gap-3 whitespace-nowrap">
      {frameGap ? <span>{Math.round(1000 / frameGap)} FPS</span> : null}
      <span>{formatMs(frame.latency_ms)}</span>
      <span className="md:hidden">{formatSigned(frame.score, 1)}</span>
    </span>
  );
}

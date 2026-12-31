import { cx } from "../../lib/cx";
import { formatMs } from "../../lib/format";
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
      className="flex min-w-0 items-center gap-2 text-title font-semibold max-md:text-[17px]"
    >
      {session.source === "none" ? null : !session.frame && !session.failure ? (
        <Spinner small />
      ) : (
        <span
          key={found ? "found" : "clear"}
          aria-hidden="true"
          className={cx(
            "patch-in mx-[3px] size-2 shrink-0 rounded-full transition-colors duration-200",
            found ? "bg-patch" : session.failure ? "bg-danger" : "bg-faint",
          )}
        />
      )}
      <span key={text} className="fade-in truncate">
        {text}
      </span>
    </p>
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

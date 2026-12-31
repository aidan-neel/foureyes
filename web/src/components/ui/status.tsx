import { CircleNotch } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import type { Resource } from "../../hooks/use-resource";
import { cx } from "../../lib/cx";
import { Button } from "./button";

interface SpinnerProps {
  /** Missing where the text next to the spinner already says it. */
  readonly label?: string;
  readonly small?: boolean;
  readonly className?: string;
}

export function Spinner({ label, small = false, className }: SpinnerProps) {
  const notch = <CircleNotch size={small ? 14 : 18} aria-hidden className="spin shrink-0" />;
  if (!label) return notch;
  return (
    <span role="status" aria-label={label} className={cx("fade-late text-dim", className)}>
      {notch}
    </span>
  );
}

interface NoticeProps {
  readonly title: string;
  readonly detail?: string | undefined;
  readonly action?: ReactNode;
}

export function Notice({ title, detail, action }: NoticeProps) {
  return (
    <div className="fade-in flex h-full min-h-60 flex-col items-center justify-center gap-4 p-6 text-center">
      <div className="max-w-80">
        <p className="text-title font-semibold text-ink">{title}</p>
        {detail ? <p className="mt-1 text-pretty text-dim">{detail}</p> : null}
      </div>
      {action}
    </div>
  );
}

interface LoadedProps<T> {
  readonly state: Resource<T>;
  readonly label: string;
  readonly onRetry: () => void;
  readonly children: (data: T) => ReactNode;
}

export function Loaded<T>({ state, label, onRetry, children }: LoadedProps<T>) {
  if (state.status === "loading") {
    return (
      <div className="grid h-full min-h-60 place-items-center">
        <Spinner label={`Loading ${label}`} />
      </div>
    );
  }
  if (state.status === "error") {
    return (
      <Notice
        title={`Couldn’t load ${label}`}
        detail={state.message}
        action={<Button onClick={onRetry}>Retry</Button>}
      />
    );
  }
  return children(state.data);
}

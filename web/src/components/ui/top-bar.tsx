import type { ReactNode } from "react";

interface TopBarProps {
  readonly title: ReactNode;
  readonly detail?: ReactNode;
  readonly children?: ReactNode;
}

/** The name of what is open with its facts in gray beside it, and the view's actions on the right. */
export function TopBar({ title, detail, children }: TopBarProps) {
  return (
    <header className="flex h-11 shrink-0 items-center gap-3 pr-2 pl-4 touch:h-14 max-md:pr-3 max-md:pl-5 short:h-13">
      <div className="flex min-w-0 flex-1 items-baseline gap-2.5">
        {title}
        {detail ? (
          <div className="min-w-0 truncate text-dim tabular-nums max-md:hidden">{detail}</div>
        ) : null}
      </div>
      <div className="flex shrink-0 items-center gap-1.5">{children}</div>
    </header>
  );
}

export const titleClass = "truncate text-title font-medium text-ink max-md:text-[20px]";

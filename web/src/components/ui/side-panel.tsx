import type { ReactNode } from "react";

interface SidePanelProps {
  readonly label: string;
  /** Stays in view under the settings. */
  readonly footer?: ReactNode;
  readonly children: ReactNode;
}

export function SidePanel({ label, footer, children }: SidePanelProps) {
  return (
    <aside
      aria-label={label}
      className="flex w-[312px] shrink-0 flex-col border-l border-line bg-shell max-lg:w-[272px]"
    >
      <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-3">{children}</div>
      {footer ? <div className="shrink-0 border-t border-line p-3">{footer}</div> : null}
    </aside>
  );
}

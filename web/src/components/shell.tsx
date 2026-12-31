import {
  Cube,
  type Icon,
  Image as ImageIcon,
  Moon,
  Stack,
  Sun,
  VideoCamera,
} from "@phosphor-icons/react";
import type { ReactNode } from "react";
import { getLiveDefenseStatus } from "../api/client";
import type { HealthState } from "../hooks/use-health";
import { useResource } from "../hooks/use-resource";
import { cx } from "../lib/cx";
import { formatGb } from "../lib/format";
import { useOpenVersion, VIEWS, type View, versionHref } from "../lib/route";
import { setTheme, useTheme } from "../lib/theme";
import { modelVersions } from "./models/versions";
import { Bar } from "./ui/bars";
import { IconButton } from "./ui/button";

const NAV: Record<View, { readonly label: string; readonly icon: Icon }> = {
  live: { label: "Live", icon: VideoCamera },
  photo: { label: "Photo", icon: ImageIcon },
  studio: { label: "Studio", icon: Cube },
  models: { label: "Models", icon: Stack },
};

function Mark() {
  return (
    <svg viewBox="0 0 20 20" className="size-4 shrink-0" aria-hidden="true">
      <circle cx="5.5" cy="5.5" r="3.5" fill="currentColor" />
      <circle cx="14.5" cy="5.5" r="3.5" fill="currentColor" />
      <circle cx="5.5" cy="14.5" r="3.5" fill="currentColor" />
      <circle cx="14.5" cy="14.5" r="3.5" fill="var(--brand)" />
    </svg>
  );
}

export function ThemeButton({ className }: { readonly className?: string }) {
  const theme = useTheme();
  const next = theme === "dark" ? "light" : "dark";
  return (
    <IconButton
      icon={theme === "dark" ? Sun : Moon}
      label={theme === "dark" ? "Light mode" : "Dark mode"}
      side="top"
      onClick={() => setTheme(next)}
      {...(className ? { className } : {})}
    />
  );
}

const rowClass =
  "ghost flex h-7 items-center gap-2 rounded-md px-2 max-lg:justify-center touch:h-11 short:h-10";

function Versions() {
  const { state } = useResource(getLiveDefenseStatus);
  const open = useOpenVersion();
  if (state.status !== "ready") return null;
  return (
    <nav aria-label="Detectors" className="fade-in mt-5 flex min-h-0 flex-col max-lg:hidden">
      <h2 className="mb-1 px-2 text-small text-faint">Detectors</h2>
      <div className="no-scrollbar flex min-h-0 flex-col gap-px overflow-y-auto">
        {modelVersions(state.data).map(({ id, note, frozen }) => (
          <a
            key={id}
            href={versionHref(id)}
            aria-current={id === open ? "page" : undefined}
            className={cx(rowClass, "shrink-0")}
          >
            <span className="w-6 text-ink">{id}</span>
            <span className="min-w-0 flex-1 truncate">{note}</span>
            <span className="text-small text-faint tabular-nums">{frozen}</span>
          </a>
        ))}
      </div>
    </nav>
  );
}

function Gpu({ health, offline }: HealthState) {
  const used = health?.vram_used_mb;
  const total = health?.vram_total_mb;
  if (offline) return <span className="px-2 text-danger">Offline</span>;
  if (!health) return null;
  if (used == null || total == null) return <span className="px-2 text-dim">CPU</span>;
  return (
    <div className="px-2 text-small text-dim tabular-nums">
      <p className="flex justify-between">
        GPU
        <span>
          {formatGb(used)} of {Math.round(total / 1024)} GB
        </span>
      </p>
      <Bar value={used / total} color="var(--dim)" className="mt-1.5 h-1" />
    </div>
  );
}

function Sidebar({ view, health }: { readonly view: View; readonly health: HealthState }) {
  const version = useOpenVersion();
  return (
    <aside className="flex w-14 shrink-0 flex-col border-r border-line p-2 max-md:hidden lg:w-[232px] short:py-1">
      <div className="mb-2 flex h-8 shrink-0 items-center gap-2 px-2 text-title font-medium max-lg:justify-center short:hidden">
        <Mark />
        <span className="max-lg:hidden">Foureyes</span>
        <ThemeButton className="-mr-1 ml-auto max-lg:hidden" />
      </div>
      <nav aria-label="Main" className="flex shrink-0 flex-col gap-px">
        {VIEWS.map((id) => {
          const { label, icon: Glyph } = NAV[id];
          const current = id === view;
          return (
            <a
              key={id}
              href={`#${id}`}
              aria-current={current ? "page" : undefined}
              aria-label={label}
              className={cx(
                rowClass,
                !current && "text-soft",
                current && version && "lg:bg-transparent",
              )}
            >
              <Glyph size={16} aria-hidden className="touch:size-5" />
              <span className="max-lg:hidden">{label}</span>
            </a>
          );
        })}
      </nav>
      <Versions />
      <div className="mt-auto flex flex-col gap-2 pt-3 pb-1 short:pt-0">
        <div className="max-lg:hidden">
          <Gpu {...health} />
        </div>
        <ThemeButton className="mx-auto lg:hidden" />
      </div>
    </aside>
  );
}

function TabBar({ view }: { readonly view: View }) {
  return (
    <nav
      aria-label="Main"
      className="flex shrink-0 border-t border-line bg-shell pb-safe md:hidden"
    >
      {VIEWS.map((id) => {
        const { label, icon: Glyph } = NAV[id];
        const current = id === view;
        return (
          <a
            key={id}
            href={`#${id}`}
            aria-current={current ? "page" : undefined}
            className={cx(
              "flex h-14 flex-1 flex-col items-center justify-center gap-0.5 text-[11px] leading-[14px] font-medium transition-colors duration-100",
              current ? "text-ink" : "text-faint",
            )}
          >
            <Glyph size={24} weight={current ? "fill" : "regular"} aria-hidden />
            {label}
          </a>
        );
      })}
    </nav>
  );
}

interface ShellProps {
  readonly view: View;
  readonly health: HealthState;
  readonly children: ReactNode;
}

export function Shell({ view, health, children }: ShellProps) {
  return (
    <div className="flex h-dvh flex-col bg-shell md:flex-row md:pr-[env(safe-area-inset-right)] md:pl-[env(safe-area-inset-left)]">
      <Sidebar view={view} health={health} />
      <main className="min-h-0 min-w-0 flex-1 overflow-hidden bg-canvas pt-safe">{children}</main>
      <TabBar view={view} />
    </div>
  );
}

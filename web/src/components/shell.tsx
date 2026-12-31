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
import type { HealthState } from "../hooks/use-health";
import { cx } from "../lib/cx";
import { formatGb } from "../lib/format";
import { VIEWS, type View } from "../lib/route";
import { setTheme, useTheme } from "../lib/theme";
import { IconButton } from "./ui/button";

const NAV: Record<View, { readonly label: string; readonly icon: Icon }> = {
  live: { label: "Live", icon: VideoCamera },
  photo: { label: "Photo", icon: ImageIcon },
  studio: { label: "Studio", icon: Cube },
  models: { label: "Models", icon: Stack },
};

function Mark() {
  return (
    <svg viewBox="0 0 20 20" className="size-5 shrink-0" aria-hidden="true">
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

function gpuText({ health, offline }: HealthState) {
  if (offline) return "Offline";
  if (!health) return "";
  if (health.vram_used_mb == null || health.vram_total_mb == null) return "CPU";
  return `GPU ${formatGb(health.vram_used_mb)} of ${Math.round(health.vram_total_mb / 1024)} GB`;
}

function Sidebar({ view, health }: { readonly view: View; readonly health: HealthState }) {
  return (
    <aside className="flex w-14 shrink-0 flex-col p-2 max-md:hidden lg:w-[200px] short:py-1">
      <div className="mb-3 flex h-10 short:mb-0 items-center gap-2.5 px-2.5 text-title font-semibold">
        <Mark />
        <span className="max-lg:hidden">Foureyes</span>
      </div>
      <nav
        aria-label="Main"
        className="relative isolate flex flex-col gap-0.5 [--row:32px] touch:[--row:44px]"
      >
        <span
          aria-hidden
          style={{ translate: `0 calc(${VIEWS.indexOf(view)} * (var(--row) + 2px))` }}
          className="absolute inset-x-0 top-0 -z-1 h-(--row) rounded-lg bg-active transition-[translate] duration-200 ease-[cubic-bezier(0.2,0.8,0.2,1)] motion-reduce:transition-none"
        />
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
                "flex h-(--row) items-center gap-2.5 rounded-lg px-3 font-medium transition-colors duration-100",
                current ? "text-ink" : "text-dim hover:bg-hover hover:text-ink",
              )}
            >
              <Glyph size={16} weight={current ? "fill" : "regular"} aria-hidden />
              <span className="max-lg:hidden">{label}</span>
            </a>
          );
        })}
      </nav>
      <div className="mt-auto flex items-center justify-between">
        <span className="truncate pl-3 text-small text-dim tabular-nums max-lg:hidden">
          {gpuText(health)}
        </span>
        <ThemeButton className="max-lg:mx-auto" />
      </div>
    </aside>
  );
}

function TabBar({ view }: { readonly view: View }) {
  return (
    <nav aria-label="Main" className="flex shrink-0 bg-shell pb-safe md:hidden">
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
      <main className="min-h-0 min-w-0 flex-1 overflow-hidden bg-canvas pt-safe md:my-2 md:mr-2 md:rounded-xl short:my-1 md:shadow-[0_0_0_0.5px_var(--line)]">
        {children}
      </main>
      <TabBar view={view} />
    </div>
  );
}

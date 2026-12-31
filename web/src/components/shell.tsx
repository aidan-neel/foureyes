import {
  Cube,
  type Icon,
  Image as ImageIcon,
  Moon,
  Stack,
  Sun,
  VideoCamera,
} from "@phosphor-icons/react";
import { Meter, MeterIndicator } from "@ui-sdk/react/meter";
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
      onClick={() => setTheme(next)}
      {...(className ? { className } : {})}
    />
  );
}

function GpuMeter({ health, offline }: HealthState) {
  if (offline) return <span className="font-medium text-danger">Offline</span>;
  if (!health) return null;
  const { vram_used_mb: used, vram_total_mb: total } = health;
  if (!total) return <span className="text-dim">CPU</span>;
  return (
    <span className="flex items-center gap-2.5 text-dim tabular-nums max-lg:hidden">
      GPU
      <Meter
        aria-label="GPU memory"
        value={used}
        max={total}
        className="h-1.5 w-24 overflow-hidden rounded-[2px] bg-active"
      >
        <MeterIndicator className="block h-full bg-brand transition-[width] duration-300" />
      </Meter>
      {formatGb(used)} / {Math.round(total / 1024)} GB
    </span>
  );
}

function TopBar({ view, health }: { readonly view: View; readonly health: HealthState }) {
  return (
    <header className="flex h-12 shrink-0 items-stretch gap-6 border-b border-line px-4 max-md:hidden short:h-11">
      <span className="flex items-center gap-2.5 text-title font-semibold">
        <Mark />
        Foureyes
      </span>
      <nav aria-label="Main" className="flex">
        {VIEWS.map((id) => {
          const { label, icon: Glyph } = NAV[id];
          const current = id === view;
          return (
            <a
              key={id}
              href={`#${id}`}
              aria-current={current ? "page" : undefined}
              className={cx(
                "relative flex items-center gap-2 px-3.5 font-medium transition-colors duration-100 -outline-offset-2",
                current
                  ? "text-ink after:absolute after:inset-x-0 after:-bottom-px after:h-0.5 after:bg-brand"
                  : "text-dim hover:text-ink",
              )}
            >
              <Glyph size={16} weight={current ? "fill" : "regular"} aria-hidden />
              {label}
            </a>
          );
        })}
      </nav>
      <div className="ml-auto flex items-center gap-3">
        <GpuMeter {...health} />
        <ThemeButton />
      </div>
    </header>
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
              current ? "text-brand" : "text-faint",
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
    <div className="flex h-dvh flex-col bg-shell md:pr-[env(safe-area-inset-right)] md:pl-[env(safe-area-inset-left)]">
      <TopBar view={view} health={health} />
      <main className="min-h-0 min-w-0 flex-1 overflow-hidden bg-canvas pt-safe">{children}</main>
      <TabBar view={view} />
    </div>
  );
}

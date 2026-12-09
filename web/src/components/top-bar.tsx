import { Eject, Moon, Sun } from "@mynaui/icons-react";
import { Button, Pill, SegmentedControl, Tooltip, toast, useTheme } from "@neel-ui/react";
import { useState } from "react";
import { unloadSim } from "../api/client";
import type { Health } from "../api/schema";
import { errorMessage } from "../hooks/use-resource";
import { formatGb } from "../lib/format";

export type View = "patches" | "sim" | "bench" | "defense";

type ThemeChoice = "obsidian" | "daylight";

const VIEW_OPTIONS = [
  { value: "patches", label: "Patches" },
  { value: "sim", label: "3D Sim" },
  { value: "bench", label: "Benchmarks & Dataset" },
  { value: "defense", label: "Defense" },
] as const;

const THEME_OPTIONS = [
  { value: "obsidian", icon: <Moon />, ariaLabel: "Obsidian" },
  { value: "daylight", icon: <Sun />, ariaLabel: "Daylight" },
] as const;

interface TopBarProps {
  readonly view: View;
  readonly onViewChange: (view: View) => void;
  readonly health: Health | null;
  readonly offline: boolean;
  readonly onHealthChange: () => Promise<void>;
}

function VramPill({ health, offline }: Pick<TopBarProps, "health" | "offline">) {
  if (offline) {
    return (
      <Pill tone="danger" dot>
        Offline
      </Pill>
    );
  }

  if (!health) {
    return (
      <Pill face="code" dot>
        –
      </Pill>
    );
  }

  if (!health.gpu_available) {
    return (
      <Pill face="code" dot>
        CPU
      </Pill>
    );
  }

  const tone = health.busy ? "warning" : health.sim_loaded ? "success" : "neutral";

  return (
    <Pill face="code" tone={tone} dot title={health.gpu_name}>
      {formatGb(health.vram_used_mb)} / {formatGb(health.vram_total_mb)} GB
    </Pill>
  );
}

export function TopBar({ view, onViewChange, health, offline, onHealthChange }: TopBarProps) {
  const { theme, setTheme } = useTheme();
  const [unloading, setUnloading] = useState(false);
  const canUnload = Boolean(health?.sim_loaded) && !health?.busy && !unloading;
  const themeValue: ThemeChoice = theme.appearance === "light" ? "daylight" : "obsidian";

  const unload = async () => {
    setUnloading(true);

    try {
      await unloadSim();
      await onHealthChange();
    } catch (cause) {
      toast.error(`Unload failed: ${errorMessage(cause)}`);
    } finally {
      setUnloading(false);
    }
  };

  return (
    <header className="sticky top-0 z-30 flex shrink-0 flex-wrap items-center gap-x-2 gap-y-2 border-line border-b bg-chrome px-4 py-2 sm:px-5">
      <h1 className="font-semibold text-title tracking-tight">yolo-patch-forge</h1>
      <VramPill health={health} offline={offline} />
      <Tooltip content={health?.sim_loaded ? "Unload simulator" : "Simulator not loaded"}>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="Unload simulator"
          disabled={!canUnload}
          onClick={() => void unload()}
        >
          <Eject />
        </Button>
      </Tooltip>
      <div className="flex-1" />
      <SegmentedControl
        size="sm"
        aria-label="View"
        options={VIEW_OPTIONS}
        value={view}
        onValueChange={onViewChange}
        className="order-last sm:order-none"
      />
      <SegmentedControl
        size="sm"
        aria-label="Theme"
        options={THEME_OPTIONS}
        value={themeValue}
        onValueChange={(value) => setTheme(value)}
      />
    </header>
  );
}

import { Box, Eye, FileText, Printer } from "@mynaui/icons-react";
import {
  Button,
  buttonClass,
  Dialog,
  DialogBody,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  EmptyState,
  Pill,
  SegmentedControl,
} from "@neel-ui/react";
import { useId, useMemo, useState } from "react";
import type { Backend, Patch, PatchMode } from "../api/schema";
import {
  BACKEND_LABELS,
  formatCm,
  formatConf,
  formatLoss,
  formatPercent,
  formatRate,
  humanize,
  MODE_LABELS,
  shortSuite,
} from "../lib/format";
import { FpiBenchTable } from "./fpi-bench";
import { Stat, ZoomImage } from "./media";

const HERO_SUITE = "suite_v3_epson_matte";

type BackendFilter = "all" | Backend;
type ModeFilter = "all" | PatchMode;

const MODE_OPTIONS = [
  { value: "all", label: "All" },
  { value: "fni", label: MODE_LABELS.fni },
  { value: "fpi", label: MODE_LABELS.fpi },
] as const;

const BACKEND_OPTIONS = [
  { value: "all", label: "All" },
  { value: "phys3d_eot", label: BACKEND_LABELS.phys3d_eot },
  { value: "3d_world", label: BACKEND_LABELS["3d_world"] },
  { value: "2d_eot", label: BACKEND_LABELS["2d_eot"] },
] as const;

const dimensions = (patch: Patch) =>
  `${formatCm(patch.physical_width_cm, patch.physical_height_cm)} · ${patch.print_dpi} DPI`;

function PatchPills({ patch }: { readonly patch: Patch }) {
  return (
    <ul className="flex flex-wrap gap-1">
      <li>
        <Pill size="sm" tone={patch.mode === "fni" ? "accent" : "info"}>
          {MODE_LABELS[patch.mode]}
        </Pill>
      </li>
      <li>
        <Pill size="sm" tone={patch.backend === "2d_eot" ? "neutral" : "success"}>
          {BACKEND_LABELS[patch.backend]}
        </Pill>
      </li>
      <li>
        <Pill size="sm" face="code">
          {patch.target_class}
        </Pill>
      </li>
    </ul>
  );
}

function PrintLink({
  patch,
  label = "Print PNG",
}: {
  readonly patch: Patch;
  readonly label?: string;
}) {
  if (!patch.has_print_ready) {
    return (
      <Button variant="secondary" size="sm" disabled>
        <Printer />
        No print file
      </Button>
    );
  }

  return (
    <a
      href={patch.print_url}
      download
      aria-label={`${label} for ${humanize(patch.preset)}`}
      className={buttonClass({ variant: "secondary", size: "sm" })}
    >
      <Printer />
      {label}
    </a>
  );
}

const posterHit = (patch: Patch) =>
  patch.fpi_bench.find((bench) => bench.range === "near")?.primary_hit_rate ?? null;

function SheetLinks({ patch }: { readonly patch: Patch }) {
  return patch.print_sheet_urls.map((url) => (
    <a
      key={url}
      href={url}
      download
      aria-label={`Tiled Letter print sheet for ${humanize(patch.preset)}`}
      className={buttonClass({ variant: "secondary", size: "sm" })}
    >
      <FileText />
      Letter PDF
    </a>
  ));
}

interface CardProps {
  readonly patch: Patch;
  readonly onInspect: () => void;
  readonly onSimulate: () => void;
}

function PatchCard({ patch, onInspect, onSimulate }: CardProps) {
  return (
    <article className="flex flex-col gap-3 rounded-card bg-panel p-3 shadow-[inset_0_0_0_1px_var(--color-line)]">
      <button
        type="button"
        onClick={onInspect}
        aria-label={`Inspect ${humanize(patch.preset)}`}
        className="group aspect-square overflow-hidden rounded-[calc(var(--radius-card)-0.375rem)] bg-chrome outline-none focus-visible:ring-2 focus-visible:ring-primary"
      >
        <img
          src={patch.raw_url}
          alt=""
          loading="lazy"
          draggable={false}
          className="size-full object-cover transition-transform duration-200 ease-out group-hover:scale-[1.02] motion-reduce:transition-none"
        />
      </button>
      <div className="flex flex-col gap-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <h3 className="truncate font-medium text-body" title={patch.name}>
            {humanize(patch.preset)}
          </h3>
          <span className="shrink-0 text-fg-faint text-meta">{shortSuite(patch.suite_label)}</span>
        </div>
        <PatchPills patch={patch} />
      </div>
      <dl className="grid grid-cols-[1fr_1fr_1fr_auto] gap-2 border-line border-t pt-2.5">
        <Stat label="y11 ASR" value={formatRate(patch.asr_yolo11n)} />
        <Stat label="y8 ASR" value={formatRate(patch.asr_yolov8n)} />
        {posterHit(patch) === null ? (
          <Stat label="Conf" value={formatConf(patch.mean_conf_yolo11n)} />
        ) : (
          <Stat label="Poster" value={formatRate(posterHit(patch))} />
        )}
        <Stat label="TV / NPS" value={`${patch.tv_loss.toFixed(2)}/${patch.nps_loss.toFixed(2)}`} />
      </dl>
      <p className="font-mono text-fg-muted text-meta tabular-nums">{dimensions(patch)}</p>
      <div className="mt-auto flex flex-wrap gap-1.5">
        <PrintLink patch={patch} />
        <Button variant="ghost" size="sm" onClick={onInspect}>
          <Eye />
          Inspect
        </Button>
        <Button variant="ghost" size="sm" onClick={onSimulate}>
          <Box />
          3D Sim
        </Button>
      </div>
    </article>
  );
}

interface DetailProps {
  readonly patch: Patch | null;
  readonly onClose: () => void;
  readonly onSimulate: (patchId: string) => void;
}

function PatchDetail({ patch, onClose, onSimulate }: DetailProps) {
  return (
    <Dialog open={patch !== null} onOpenChange={(open) => (open ? undefined : onClose())}>
      <DialogContent size="xl">
        {patch ? (
          <>
            <DialogHeader>
              <DialogTitle>{humanize(patch.preset)}</DialogTitle>
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <PatchPills patch={patch} />
                <Pill size="sm" face="code">
                  {shortSuite(patch.suite_label)}
                </Pill>
              </div>
            </DialogHeader>
            <DialogBody className="flex flex-col gap-5 pb-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-[180px_minmax(0,1fr)]">
                <ZoomImage src={patch.raw_url} title="Patch" aspect="aspect-square" />
                <dl className="grid grid-cols-2 content-start gap-x-4 gap-y-3 sm:grid-cols-3">
                  <Stat label="y11 ASR" value={formatRate(patch.asr_yolo11n)} />
                  <Stat label="y8 ASR" value={formatRate(patch.asr_yolov8n)} />
                  <Stat label="World y11" value={formatRate(patch.full_world_asr_yolo11n)} />
                  <Stat label="Conf y11" value={formatConf(patch.mean_conf_yolo11n)} />
                  <Stat label="Conf y8" value={formatConf(patch.mean_conf_yolov8n)} />
                  <Stat label="World y8" value={formatRate(patch.full_world_asr_yolov8n)} />
                  <Stat label="TV" value={formatLoss(patch.tv_loss)} />
                  <Stat label="NPS" value={formatLoss(patch.nps_loss)} />
                  <Stat label="Print" value={formatPercent(patch.printability)} />
                  <Stat label="Size" value={dimensions(patch)} />
                </dl>
              </div>
              <FpiBenchTable benches={patch.fpi_bench} />
              {patch.side_by_side_urls.length > 0 ? (
                <section className="flex flex-col gap-2">
                  <h4 className="text-fg-muted text-label">Clean vs 3D patched</h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {patch.side_by_side_urls.map((url, index) => (
                      <ZoomImage key={url} src={url} title={`Proof ${index + 1}`} />
                    ))}
                  </div>
                </section>
              ) : null}
              {patch.grid_url || patch.full_world_grid_url ? (
                <section className="flex flex-col gap-2">
                  <h4 className="text-fg-muted text-label">Angle & lighting</h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {patch.grid_url ? <ZoomImage src={patch.grid_url} title="3D Grid" /> : null}
                    {patch.full_world_grid_url ? (
                      <ZoomImage src={patch.full_world_grid_url} title="Full 3D World Grid" />
                    ) : null}
                  </div>
                </section>
              ) : null}
            </DialogBody>
            <DialogFooter>
              <SheetLinks patch={patch} />
              <PrintLink patch={patch} />
              <Button size="sm" onClick={() => onSimulate(patch.id)}>
                <Box />
                Open in 3D Sim
              </Button>
            </DialogFooter>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

function suiteOptions(patches: readonly Patch[]) {
  const seen = new Map<string, string>();
  for (const patch of patches) seen.set(patch.suite, shortSuite(patch.suite_label));

  const suites = [...seen].sort(([a], [b]) => (a === HERO_SUITE ? -1 : b === HERO_SUITE ? 1 : 0));

  return [{ value: "all", label: "All" }, ...suites.map(([value, label]) => ({ value, label }))];
}

interface GalleryProps {
  readonly patches: readonly Patch[];
  readonly onSimulate: (patchId: string) => void;
}

export function PatchGallery({ patches, onSimulate }: GalleryProps) {
  const suites = useMemo(() => suiteOptions(patches), [patches]);
  const hasHero = suites.some((option) => option.value === HERO_SUITE);
  const [suite, setSuite] = useState(hasHero ? HERO_SUITE : "all");
  const [backend, setBackend] = useState<BackendFilter>("all");
  const [mode, setMode] = useState<ModeFilter>("all");
  const [inspectId, setInspectId] = useState<string | null>(null);
  const suiteLabelId = useId();
  const backendLabelId = useId();
  const modeLabelId = useId();

  const shown = patches.filter(
    (patch) =>
      (suite === "all" || patch.suite === suite) &&
      (backend === "all" || patch.backend === backend) &&
      (mode === "all" || patch.mode === mode),
  );
  const inspected = patches.find((patch) => patch.id === inspectId) ?? null;

  const simulate = (patchId: string) => {
    setInspectId(null);
    onSimulate(patchId);
  };

  return (
    <section aria-label="Patch gallery" className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex items-center gap-2">
          <span id={suiteLabelId} className="text-fg-muted text-label">
            Suite
          </span>
          <SegmentedControl
            size="sm"
            aria-labelledby={suiteLabelId}
            options={suites}
            value={suite}
            onValueChange={setSuite}
          />
        </div>
        <div className="flex items-center gap-2">
          <span id={backendLabelId} className="text-fg-muted text-label">
            Backend
          </span>
          <SegmentedControl
            size="sm"
            aria-labelledby={backendLabelId}
            options={BACKEND_OPTIONS}
            value={backend}
            onValueChange={setBackend}
          />
        </div>
        <div className="flex items-center gap-2">
          <span id={modeLabelId} className="text-fg-muted text-label">
            Attack
          </span>
          <SegmentedControl
            size="sm"
            aria-labelledby={modeLabelId}
            options={MODE_OPTIONS}
            value={mode}
            onValueChange={setMode}
          />
        </div>
        <Pill face="code" className="ml-auto">
          {shown.length} / {patches.length}
        </Pill>
      </div>
      {shown.length === 0 ? (
        <EmptyState title="No patches match" compact />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {shown.map((patch) => (
            <PatchCard
              key={patch.id}
              patch={patch}
              onInspect={() => setInspectId(patch.id)}
              onSimulate={() => onSimulate(patch.id)}
            />
          ))}
        </div>
      )}
      <PatchDetail patch={inspected} onClose={() => setInspectId(null)} onSimulate={simulate} />
    </section>
  );
}

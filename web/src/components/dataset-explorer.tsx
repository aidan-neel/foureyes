import { ChevronLeft, ChevronRight } from "@mynaui/icons-react";
import {
  Button,
  cn,
  Dialog,
  DialogBody,
  DialogContent,
  DialogHeader,
  DialogTitle,
  EmptyState,
  Pill,
  SegmentedControl,
  type SegmentedOption,
  Select,
  StatusNotice,
  Switch,
} from "@neel-ui/react";
import { type ReactNode, useEffect, useId, useState } from "react";
import { getDataset } from "../api/client";
import {
  type Dataset,
  type DatasetItem,
  type DatasetQuery,
  PATCH_MODES,
  type PatchMode,
  SCENE_LABELS,
  type SceneLabel,
  SPLITS,
  type Split,
} from "../api/schema";
import { errorMessage } from "../hooks/use-resource";
import { formatRate, humanize, MODE_LABELS, SCENE_LABEL_NAMES } from "../lib/format";
import { Frame, SkeletonGrid, Stat } from "./media";

const PAGE_SIZE = 24;
const ALL = "all";
const MASK_TINT = "rgb(16 185 129 / 0.55)";

interface Filters {
  readonly split: typeof ALL | Split;
  readonly label: typeof ALL | SceneLabel;
  readonly mode: typeof ALL | PatchMode;
  readonly targetClass: string;
}

const ALL_OPTION = { value: ALL, label: "All" } as const;

const SPLIT_OPTIONS: readonly SegmentedOption<Filters["split"]>[] = [
  ALL_OPTION,
  ...SPLITS.map((value) => ({ value, label: value })),
];
const LABEL_OPTIONS: readonly SegmentedOption<Filters["label"]>[] = [
  ALL_OPTION,
  ...SCENE_LABELS.map((value) => ({ value, label: SCENE_LABEL_NAMES[value] })),
];
const MODE_OPTIONS: readonly SegmentedOption<Filters["mode"]>[] = [
  ALL_OPTION,
  ...PATCH_MODES.map((value) => ({ value, label: MODE_LABELS[value] })),
];

const DEFAULT_FILTERS: Filters = { split: ALL, label: ALL, mode: ALL, targetClass: ALL };

function toQuery(filters: Filters, page: number): DatasetQuery {
  return {
    split: filters.split === ALL ? null : filters.split,
    label: filters.label === ALL ? null : filters.label,
    mode: filters.mode === ALL ? null : filters.mode,
    targetClass: filters.targetClass === ALL ? null : filters.targetClass,
    page,
    pageSize: PAGE_SIZE,
  };
}

interface DatasetState {
  readonly data: Dataset | null;
  readonly loading: boolean;
  readonly error: string | null;
}

function useDataset(query: DatasetQuery): DatasetState {
  const [state, setState] = useState<DatasetState>({ data: null, loading: true, error: null });
  const { split, label, mode, targetClass, page, pageSize } = query;

  useEffect(() => {
    const controller = new AbortController();
    setState((current) => ({ ...current, loading: true, error: null }));

    getDataset({ split, label, mode, targetClass, page, pageSize }, controller.signal)
      .then((data) => setState({ data, loading: false, error: null }))
      .catch((cause: unknown) => {
        if (controller.signal.aborted) return;
        setState((current) => ({ ...current, loading: false, error: errorMessage(cause) }));
      });

    return () => controller.abort();
  }, [split, label, mode, targetClass, page, pageSize]);

  return state;
}

function SceneImage({ item, mask }: { readonly item: DatasetItem; readonly mask: boolean }) {
  const showMask = mask && item.mask_url !== null;

  return (
    <>
      <img
        src={item.image_url}
        alt={`${SCENE_LABEL_NAMES[item.label]} scene ${item.sample_id}`}
        loading="lazy"
        draggable={false}
        className="absolute inset-0 size-full object-contain"
      />
      {item.mask_url ? (
        <span
          aria-hidden="true"
          className={cn(
            "pointer-events-none absolute inset-0 transition-opacity duration-200 motion-reduce:transition-none",
            showMask ? "opacity-100" : "opacity-0",
          )}
          style={{
            backgroundColor: MASK_TINT,
            maskImage: `url("${item.mask_url}")`,
            maskMode: "luminance",
            maskSize: "contain",
            maskPosition: "center",
            maskRepeat: "no-repeat",
          }}
        />
      ) : null}
    </>
  );
}

function outcome(item: DatasetItem) {
  if (item.attack_succeeded === null) return null;

  return item.attack_succeeded ? (
    <Pill size="sm" tone="success">
      Hit
    </Pill>
  ) : (
    <Pill size="sm">Miss</Pill>
  );
}

const labelTone = (label: SceneLabel) =>
  label === "adversarial_patch" ? "accent" : label === "benign_overlay" ? "info" : "neutral";

function SampleCard({
  item,
  mask,
  onInspect,
}: {
  readonly item: DatasetItem;
  readonly mask: boolean;
  readonly onInspect: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onInspect}
      aria-label={`Inspect ${item.sample_id}`}
      className="group flex flex-col gap-2 rounded-card bg-panel p-2 text-left shadow-[inset_0_0_0_1px_var(--color-line)] outline-none transition-shadow hover:shadow-[inset_0_0_0_1px_var(--color-edge-strong)] focus-visible:ring-2 focus-visible:ring-primary"
    >
      <div className="relative aspect-square overflow-hidden rounded-[calc(var(--radius-card)-0.25rem)] bg-chrome">
        <SceneImage item={item} mask={mask} />
      </div>
      <div className="flex flex-wrap items-center gap-1 px-0.5">
        <Pill size="sm" tone={labelTone(item.label)}>
          {SCENE_LABEL_NAMES[item.label]}
        </Pill>
        {item.attack_mode ? <Pill size="sm">{MODE_LABELS[item.attack_mode]}</Pill> : null}
        {outcome(item)}
        <span className="ml-auto font-mono text-fg-faint text-meta tabular-nums">
          {item.split} · {item.distance_m.toFixed(1)} m
        </span>
      </div>
    </button>
  );
}

function SampleDetail({
  item,
  onClose,
}: {
  readonly item: DatasetItem | null;
  readonly onClose: () => void;
}) {
  const [mask, setMask] = useState(true);

  return (
    <Dialog open={item !== null} onOpenChange={(open) => (open ? undefined : onClose())}>
      <DialogContent size="xl">
        {item ? (
          <>
            <DialogHeader>
              <DialogTitle className="font-mono">{item.sample_id}</DialogTitle>
            </DialogHeader>
            <DialogBody className="flex flex-col gap-4 pb-5">
              <div className="flex items-center justify-end">
                <Switch size="sm" label="Mask Overlay" checked={mask} onCheckedChange={setMask} />
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <figure className="flex flex-col gap-1.5">
                  <Frame className="relative aspect-square">
                    <SceneImage item={item} mask={mask} />
                  </Frame>
                  <figcaption className="text-fg-muted text-meta">Patched</figcaption>
                </figure>
                <figure className="flex flex-col gap-1.5">
                  <Frame className="relative aspect-square">
                    {item.clean_url ? (
                      <img
                        src={item.clean_url}
                        alt="Clean scene"
                        className="absolute inset-0 size-full object-contain"
                      />
                    ) : null}
                  </Frame>
                  <figcaption className="text-fg-muted text-meta">Clean</figcaption>
                </figure>
              </div>
              {item.mask_url ? (
                <figure className="flex max-w-60 flex-col gap-1.5">
                  <Frame className="relative aspect-square">
                    <img
                      src={item.mask_url}
                      alt="Binary patch mask"
                      className="absolute inset-0 size-full object-contain"
                    />
                  </Frame>
                  <figcaption className="text-fg-muted text-meta">Mask</figcaption>
                </figure>
              ) : null}
              <dl className="grid grid-cols-2 gap-x-4 gap-y-3 border-line border-t pt-3 sm:grid-cols-4">
                <Stat label="Label" value={SCENE_LABEL_NAMES[item.label]} />
                <Stat label="Split" value={item.split} />
                <Stat label="Patch" value={item.patch_id ?? "–"} />
                <Stat label="Target" value={item.target_class_name ?? "–"} />
                <Stat label="World" value={humanize(item.world_scene)} />
                <Stat
                  label="Surface"
                  value={item.surface_type ? humanize(item.surface_type) : "–"}
                />
                <Stat label="Lighting" value={humanize(item.lighting)} />
                <Stat label="Distance" value={`${item.distance_m.toFixed(2)} m`} />
                <Stat label="Azimuth" value={`${item.azimuth_deg.toFixed(1)}°`} />
                <Stat label="Elevation" value={`${item.elevation_deg.toFixed(1)}°`} />
                <Stat label="Area" value={formatRate(item.patch_area_frac)} />
                <Stat
                  label="Dets"
                  value={`${item.clean_target_dets} → ${item.patched_target_dets}`}
                />
                <Stat
                  label="Box"
                  value={
                    item.patch_box_xyxy
                      ? item.patch_box_xyxy.map((v) => Math.round(v)).join(", ")
                      : "–"
                  }
                />
                <Stat
                  label="Attack"
                  value={
                    item.attack_succeeded === null ? "–" : item.attack_succeeded ? "Hit" : "Miss"
                  }
                />
              </dl>
            </DialogBody>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

function Summary({ data }: { readonly data: Dataset }) {
  const scenes = Object.values(data.scene_counts).reduce((sum, count) => sum + count, 0);

  return (
    <ul aria-label="Dataset summary" className="flex flex-wrap gap-1.5">
      <li>
        <Pill face="code">
          {data.dataset_name} {data.version}
        </Pill>
      </li>
      <li>
        <Pill face="code">
          {data.patch_count} patches · {data.benign_texture_count} benign · {scenes} scenes
        </Pill>
      </li>
      <li>
        <Pill tone={data.split_disjoint_verified ? "success" : "warning"} dot>
          {data.split_disjoint_verified ? "Disjoint" : "Unverified"}
        </Pill>
      </li>
    </ul>
  );
}

function FilterGroup({
  label,
  children,
}: {
  readonly label: string;
  readonly children: (id: string) => ReactNode;
}) {
  const id = useId();

  return (
    <div className="flex items-center gap-2">
      <span id={id} className="text-fg-muted text-label">
        {label}
      </span>
      {children(id)}
    </div>
  );
}

export function DatasetExplorer() {
  const [filters, setFilters] = useState(DEFAULT_FILTERS);
  const [page, setPage] = useState(1);
  const [mask, setMask] = useState(false);
  const [inspectId, setInspectId] = useState<string | null>(null);
  const [classes, setClasses] = useState<readonly string[]>([]);
  const state = useDataset(toQuery(filters, page));
  const { data } = state;
  const pages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const inspected = data?.items.find((item) => item.sample_id === inspectId) ?? null;

  useEffect(() => {
    if (data && data.classes.length > 0) setClasses(data.classes);
  }, [data]);

  const update = (patch: Partial<Filters>) => {
    setFilters((current) => ({ ...current, ...patch }));
    setPage(1);
  };

  const classOptions = [
    { value: ALL, label: "All classes" },
    ...classes.map((value) => ({ value, label: value })),
  ];

  if (data && !data.available) {
    return (
      <EmptyState title="Dataset not generated" description="Run the dataset generator first." />
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <FilterGroup label="Split">
          {(id) => (
            <SegmentedControl
              size="sm"
              aria-labelledby={id}
              options={SPLIT_OPTIONS}
              value={filters.split}
              onValueChange={(split) => update({ split })}
            />
          )}
        </FilterGroup>
        <FilterGroup label="Label">
          {(id) => (
            <SegmentedControl
              size="sm"
              aria-labelledby={id}
              options={LABEL_OPTIONS}
              value={filters.label}
              onValueChange={(label) => update({ label })}
            />
          )}
        </FilterGroup>
        <FilterGroup label="Mode">
          {(id) => (
            <SegmentedControl
              size="sm"
              aria-labelledby={id}
              options={MODE_OPTIONS}
              value={filters.mode}
              onValueChange={(mode) => update({ mode })}
            />
          )}
        </FilterGroup>
        <Select
          size="sm"
          aria-label="Target class"
          options={classOptions}
          value={filters.targetClass}
          onValueChange={(targetClass) => update({ targetClass })}
          className="w-40"
        />
      </div>
      <div className="flex flex-wrap items-center gap-3">
        {data ? <Summary data={data} /> : null}
        <div className="flex-1" />
        <Switch size="sm" label="Mask Overlay" checked={mask} onCheckedChange={setMask} />
      </div>
      {state.error ? (
        <StatusNotice tone="danger" title="Dataset did not load" description={state.error} />
      ) : null}
      {state.loading && !data ? (
        <SkeletonGrid
          label="Loading scenes"
          aspect="aspect-square"
          className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-4"
        />
      ) : null}
      {data && data.items.length === 0 ? <EmptyState title="No scenes match" compact /> : null}
      {data && data.items.length > 0 ? (
        <div
          aria-busy={state.loading}
          className={cn(
            "grid grid-cols-2 gap-3 transition-opacity duration-150 md:grid-cols-3 xl:grid-cols-4 motion-reduce:transition-none",
            state.loading && "opacity-60",
          )}
        >
          {data.items.map((item) => (
            <SampleCard
              key={item.sample_id}
              item={item}
              mask={mask}
              onInspect={() => setInspectId(item.sample_id)}
            />
          ))}
        </div>
      ) : null}
      {data && data.total > 0 ? (
        <nav aria-label="Pages" className="flex items-center justify-center gap-2">
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Previous page"
            disabled={page <= 1}
            onClick={() => setPage(page - 1)}
          >
            <ChevronLeft />
          </Button>
          <span className="font-mono text-fg-muted text-label tabular-nums">
            {page} / {pages} · {data.total}
          </span>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Next page"
            disabled={page >= pages}
            onClick={() => setPage(page + 1)}
          >
            <ChevronRight />
          </Button>
        </nav>
      ) : null}
      <SampleDetail item={inspected} onClose={() => setInspectId(null)} />
    </div>
  );
}

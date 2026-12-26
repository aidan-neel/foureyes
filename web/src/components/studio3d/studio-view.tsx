import {
  Cloud,
  EyeOff,
  Lamp,
  Moon,
  MoonStar,
  Search,
  Sun,
  Sunset,
  X,
  Zap,
} from "@mynaui/icons-react";
import { Button, cn, Input, Pill, SegmentedControl, StatusNotice } from "@neel-ui/react";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Catalog, GalleryPatch } from "../../api/photoreal-schema";
import type {
  StudioCatalog,
  StudioDetectFrameResponse,
  StudioLightingPreset,
  StudioMountPreset,
  StudioPathTraceRequest,
  StudioPathTraceResponse,
  StudioWorldPreset,
} from "../../api/studio3d-schema";
import { errorMessage } from "../../hooks/use-resource";
import { renderControls, usePathTrace } from "./pathtrace-modal";
import type {
  StudioEngineHandle,
  StudioLoadState,
  StudioSceneState,
  StudioTelemetry,
} from "./studio-types";
import { rangeClass, useVision, ViewportDock, ViewportStatus } from "./vision-overlay";

export interface StudioViewProps {
  readonly catalog: Catalog;
  readonly studioCatalog: StudioCatalog;
  readonly initialPatchId?: string | null;
  readonly onDetectFrame: (
    blob: Blob,
    models: readonly string[],
    runFoureyes: boolean,
  ) => Promise<StudioDetectFrameResponse>;
  readonly onPathTrace: (req: StudioPathTraceRequest) => Promise<StudioPathTraceResponse>;
  readonly createEngine: (
    container: HTMLElement,
    catalog: StudioCatalog,
    callbacks: {
      onTelemetry: (t: StudioTelemetry) => void;
      onLoadState: (s: StudioLoadState) => void;
    },
  ) => StudioEngineHandle;
}

function lighting(p: StudioLightingPreset) {
  return {
    lightingId: p.id,
    sunElevationDeg: p.sun_elevation_deg,
    sunAzimuthDeg: p.sun_azimuth_deg,
    sunIntensity: p.sun_intensity,
    kelvin: p.kelvin,
    exposure: p.exposure,
  };
}
function mount(p: StudioMountPreset) {
  return { mountId: p.id, bowCm: p.default_bow_cm, tiltDeg: p.default_tilt_deg };
}
function world(p: StudioWorldPreset, catalog: StudioCatalog) {
  const m = catalog.mounts.find((x) => x.id === p.default_mount) ?? catalog.mounts[0];
  const l = catalog.lighting.find((x) => x.id === p.default_lighting) ?? catalog.lighting[0];
  if (!m || !l) throw new Error("Scene presets unavailable");
  return { worldId: p.id, ...mount(m), ...lighting(l) };
}
function rank(p: GalleryPatch) {
  if (p.id.includes("fpi_v6_")) return 0;
  if (p.id.includes("fpi_apex_v5_master")) return 1;
  return p.objective === "fpi" ? 2 : 3;
}

const section = "grid gap-2 border-line/60 border-b px-4 py-3";
const heading = "font-medium text-label text-fg";
const selected = "text-fg-secondary hover:text-fg aria-pressed:bg-selected aria-pressed:text-fg";
const hiddenClose = "absolute right-3 top-3 lg:hidden";
type Change = (delta: Partial<StudioSceneState>) => void;

function Library({
  patches,
  patch,
  choose,
  catalog,
  scene,
  change,
  close,
}: {
  patches: GalleryPatch[];
  patch: GalleryPatch | null;
  choose: (patch: GalleryPatch) => void;
  catalog: StudioCatalog;
  scene: StudioSceneState;
  change: Change;
  close: () => void;
}) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState(
    patch?.objective === "misclassify" ? "all" : (patch?.objective ?? "fpi"),
  );
  const query = search.trim().toLowerCase();
  const results = patches.filter(
    (p) =>
      (filter === "all" || filter === p.objective) &&
      `${p.name} ${p.id}`.toLowerCase().includes(query),
  );
  return (
    <aside className="relative flex h-full w-[264px] max-w-[100vw] shrink-0 flex-col overflow-y-auto border-line/60 border-r bg-sidebar max-lg:absolute max-lg:left-0 max-lg:z-10">
      <Button
        size="icon"
        variant="quiet"
        className={hiddenClose}
        aria-label="Close library"
        onClick={close}
      >
        <X />
      </Button>
      <section className={section}>
        <h2 className={heading}>Scene</h2>
        <select
          aria-label="Scene"
          className="h-8 min-w-0 rounded-control bg-panel px-2"
          value={scene.worldId}
          onChange={(e) => {
            const next = catalog.worlds.find((w) => w.id === e.target.value);
            if (next) change(world(next, catalog));
          }}
        >
          {(["dust2", "architectural"] as const).map((group) => (
            <optgroup key={group} label={group === "dust2" ? "Dust II" : "Architectural"}>
              {catalog.worlds
                .filter((w) => w.group === group)
                .map((w) => (
                  <option key={w.id} value={w.id}>
                    {w.id === "gallery_hallway"
                      ? "Concrete Gallery"
                      : w.id === "tactical_warehouse"
                        ? "Warehouse Bay"
                        : w.label}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
        <h2 className={heading}>Mount</h2>
        <div className="grid grid-cols-2 gap-1">
          {catalog.mounts.map((m) => (
            <Button
              key={m.id}
              variant="ghost"
              className={cn(selected, "text-meta")}
              aria-pressed={scene.mountId === m.id}
              onClick={() => change(mount(m))}
            >
              {m.id === "easel_board" ? "Easel" : m.label}
            </Button>
          ))}
        </div>
      </section>
      <div className="grid gap-2 px-4 pt-4 pb-2">
        <h2 className={cn(heading, "flex justify-between")}>
          Patches <span className="text-fg-muted tabular-nums">{results.length}</span>
        </h2>
        <Input
          leading={<Search />}
          aria-label="Search patches"
          placeholder="Search patches"
          clearable
          value={search}
          onChange={(e) => setSearch(e.currentTarget.value)}
        />
        <SegmentedControl
          size="sm"
          fullWidth
          aria-label="Objective"
          value={filter}
          onValueChange={setFilter}
          options={[
            { value: "fpi", label: "FPI" },
            { value: "all", label: "All" },
            { value: "fni", label: "FNI" },
          ]}
        />
      </div>
      <div className="min-h-28 flex-1 overflow-y-auto px-2 pb-2">
        {results.map((p) => (
          <Button
            key={p.id}
            variant="ghost"
            className={cn(selected, "h-12 w-full justify-start gap-2 px-2")}
            title={p.name}
            aria-pressed={patch?.id === p.id}
            onClick={() => choose(p)}
          >
            <img
              src={p.thumb_url}
              loading="lazy"
              alt=""
              className="size-9 rounded-chip object-cover"
            />
            <span className="flex-1 truncate text-left">{p.name}</span>
            {filter === "all" && (
              <Pill>
                {p.objective === "misclassify" ? "Misclassify" : p.objective.toUpperCase()}
              </Pill>
            )}
          </Button>
        ))}
        {!results.length && <p className="p-4 text-center text-fg-muted">No matching patches</p>}
      </div>
    </aside>
  );
}

const lights = {
  golden_hour: Sunset,
  high_noon: Sun,
  overcast: Cloud,
  dusk_streetlamp: Moon,
  gallery_spot: Lamp,
  night_alley: MoonStar,
  dark_room: EyeOff,
  flashlight_dark: Zap,
};
function Properties({
  scene,
  catalog,
  change,
}: {
  scene: StudioSceneState;
  catalog: StudioCatalog;
  change: Change;
}) {
  function slider(
    key:
      | "sunElevationDeg"
      | "sunAzimuthDeg"
      | "kelvin"
      | "exposure"
      | "physicalSideCm"
      | "bowCm"
      | "tiltDeg",
    label: string,
    min: number,
    max: number,
    step: number,
    unit: string,
  ) {
    const value = scene[key];
    return (
      <label className="grid grid-cols-[auto_1fr] items-center gap-x-2 gap-y-0.5 text-fg-secondary text-meta">
        {label}
        <span className="text-right text-fg tabular-nums">
          {value}
          {unit}
        </span>
        <input
          aria-label={label}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          className={cn(rangeClass, "col-span-2 h-3 w-full")}
          onChange={(e) => change({ [key]: e.currentTarget.valueAsNumber })}
        />
      </label>
    );
  }
  return (
    <>
      <section className={section}>
        <h2 className={heading}>Lighting</h2>
        <div className="flex flex-wrap gap-1">
          {catalog.lighting.map((p) => {
            const Icon = lights[p.id];
            return (
              <Button
                key={p.id}
                size="sm"
                variant="ghost"
                className={cn(selected, "text-meta")}
                aria-pressed={scene.lightingId === p.id}
                onClick={() => change(lighting(p))}
              >
                <Icon />
                {p.id === "dusk_streetlamp" ? "Dusk" : p.label}
              </Button>
            );
          })}
        </div>
        {slider("sunElevationDeg", "Sun elevation", 2, 88, 1, "°")}
        {slider("sunAzimuthDeg", "Sun azimuth", -180, 180, 1, "°")}
        {slider("kelvin", "Color temperature", 2200, 10000, 100, " K")}
        {slider("exposure", "Exposure", 0.15, 2.4, 0.05, "×")}
      </section>
      <section className={section}>
        <h2 className={heading}>Poster surface</h2>
        <SegmentedControl
          aria-label="Surface mode"
          size="sm"
          fullWidth
          value={scene.surfaceMode}
          onValueChange={(surfaceMode) => change({ surfaceMode })}
          options={[
            { value: "printed", label: "Printed" },
            { value: "raw", label: "Raw" },
            { value: "gray_control", label: "Gray control" },
          ]}
          className="**:data-[slot=item]:px-1"
        />
        {slider("physicalSideCm", "Physical size", 20, 102, 1, " cm")}
        <div className="flex gap-1">
          {[20, 30, 61].map((n) => (
            <Button
              key={n}
              variant="ghost"
              size="sm"
              className={cn(selected, "flex-1 text-meta")}
              aria-pressed={scene.physicalSideCm === n}
              onClick={() => change({ physicalSideCm: n })}
            >
              {n} cm
            </Button>
          ))}
        </div>
        {slider("bowCm", "Paper bow", 0, 5, 0.1, " cm")}
        {slider("tiltDeg", "Tilt", -10, 20, 1, "°")}
      </section>
    </>
  );
}

export function StudioView(props: StudioViewProps) {
  const { worlds, mounts, lighting } = props.studioCatalog;
  const first =
    worlds.find(
      (w) => w.group === "architectural" && !props.studioCatalog.assets.dust2_available,
    ) ?? worlds[0];
  if (!first || !mounts.length || !lighting.length)
    return <StatusNotice tone="danger" title="Scene presets unavailable" />;
  return <Studio {...props} first={first} />;
}

function Studio({
  studioCatalog: catalog,
  catalog: { patches },
  initialPatchId,
  createEngine,
  onDetectFrame,
  onPathTrace,
  first,
}: StudioViewProps & { first: StudioWorldPreset }) {
  const ordered = useMemo(() => [...patches].sort((a, b) => rank(a) - rank(b)), [patches]);
  const [patch, choose] = useState(
    () => ordered.find((p) => p.id === initialPatchId) ?? ordered[0] ?? null,
  );
  const [settings, setSettings] = useState<Omit<StudioSceneState, "patchImageUrl">>(() => ({
    ...world(first, catalog),
    surfaceMode: patch ? "printed" : "gray_control",
    quality: "balanced",
    cameraMode: "orbit",
    turntable: false,
    physicalSideCm: 61,
  }));
  const scene = useMemo(
    () => ({ ...settings, patchImageUrl: patch?.image_url ?? null }),
    [settings, patch],
  );
  const change: Change = (delta) => setSettings((old) => ({ ...old, ...delta }));
  const [left, setLeft] = useState(() => window.innerWidth >= 1024);
  const [right, setRight] = useState(() => window.innerWidth >= 1024);
  const [load, setLoad] = useState<StudioLoadState | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [engine, setEngine] = useState<StudioEngineHandle | null>(null);
  const container = useRef<HTMLDivElement>(null);
  const stats = useRef<HTMLSpanElement>(null);
  const trace = usePathTrace(onPathTrace);
  const blocked = !engine || !!failure || !!load?.loading || trace.busy || trace.open;
  const vision = useVision(engine, container, catalog.eval_models, onDetectFrame, blocked);
  const { invalidate, checkPose } = vision;

  useLayoutEffect(() => {
    const el = container.current;
    if (!el) return;
    let handle: StudioEngineHandle;
    try {
      handle = createEngine(el, catalog, {
        onLoadState: setLoad,
        onTelemetry: (t) => {
          checkPose(t.cameraPose);
          if (stats.current)
            stats.current.textContent = `${t.distanceM.toFixed(1)} m · ${Math.round(t.azimuthDeg)}° · ${Math.round(t.vfovDeg)}° FOV · ${Math.round(t.fps)} FPS`;
        },
      });
      setFailure(null);
    } catch (cause) {
      setFailure(errorMessage(cause));
      return;
    }
    setEngine(handle);
    const observer = new ResizeObserver(() => {
      invalidate();
      if (el.clientWidth && el.clientHeight) handle.resize(el.clientWidth, el.clientHeight);
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      setEngine(null);
      handle.dispose();
    };
  }, [catalog, createEngine, invalidate, checkPose]);
  useLayoutEffect(() => {
    invalidate();
    engine?.applyState(scene);
  }, [scene, engine, invalidate]);

  const { action, renderer } = renderControls(
    trace,
    engine,
    container,
    scene,
    patch?.id ?? null,
    vision,
    blocked,
    change,
  );
  const toggleLeft = () => {
    if (window.innerWidth < 1024) setRight(false);
    setLeft(!left);
  };
  const toggleRight = () => {
    if (window.innerWidth < 1024) setLeft(false);
    setRight(!right);
  };
  const issue = failure || load?.error || vision.error;
  return (
    <div className="relative flex h-full min-h-0 w-full overflow-hidden bg-neutral-950 text-label">
      <div hidden={!left} className="h-full min-h-0 shrink-0">
        <Library
          patches={ordered}
          patch={patch}
          choose={choose}
          catalog={catalog}
          scene={scene}
          change={change}
          close={toggleLeft}
        />
      </div>
      <div className="@container relative isolate h-full min-h-0 min-w-0 flex-1">
        <div ref={container} className="absolute inset-0" />
        {vision.overlay}
        <ViewportStatus stats={stats} load={load} />
        {(issue || trace.notice) && (
          <div className="absolute top-1/2 left-1/2 w-[min(90%,24rem)] -translate-1/2 rounded-card bg-panel">
            {issue && (
              <StatusNotice
                tone="danger"
                title={issue}
                onDismiss={vision.error ? () => vision.setError(null) : undefined}
              />
            )}
            {trace.notice}
          </div>
        )}
        <ViewportDock
          scene={scene}
          change={change}
          reset={() => {
            invalidate();
            engine?.resetCamera();
          }}
          vision={vision}
          blocked={blocked}
          left={left}
          right={right}
          toggleLeft={toggleLeft}
          toggleRight={toggleRight}
        >
          {action(true)}
        </ViewportDock>
      </div>
      {right && (
        <aside className="relative h-full w-[288px] max-w-full shrink-0 overflow-y-auto border-line/60 border-l bg-sidebar max-lg:absolute max-lg:right-0 max-lg:z-10">
          <Button
            size="icon"
            variant="quiet"
            className={hiddenClose}
            aria-label="Close inspector"
            onClick={toggleRight}
          >
            <X />
          </Button>
          <Properties scene={scene} catalog={catalog} change={change} />
          <section className={section}>
            <h2 className={heading}>Live vision &amp; defense</h2>
            {vision.controls}
          </section>
          {renderer}
        </aside>
      )}
      {trace.dialog}
    </div>
  );
}

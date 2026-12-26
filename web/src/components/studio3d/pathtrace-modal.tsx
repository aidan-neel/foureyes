import { Aperture, ArrowLeftRight, Download, Refresh } from "@mynaui/icons-react";
import {
  Button,
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  SegmentedControl,
  Spinner,
  StatusNotice,
  Switch,
} from "@neel-ui/react";
import { type RefObject, useEffect, useMemo, useRef, useState } from "react";
import type { StudioPathTraceRequest, StudioPathTraceResponse } from "../../api/studio3d-schema";
import { errorMessage } from "../../hooks/use-resource";
import type { StudioEngineHandle, StudioSceneState } from "./studio-types";
import type { StudioViewProps } from "./studio-view";
import { ModelLabel, type useVision, Verdict, VisionOverlay } from "./vision-overlay";

interface Capture {
  request: StudioPathTraceRequest;
  webgl: Blob;
  result: StudioPathTraceResponse;
}

const caption =
  "pointer-events-none absolute z-10 top-3 rounded-full bg-black/65 px-2.5 py-1 font-medium text-meta text-white backdrop-blur-sm";

function Compare({ capture }: { capture: Capture }) {
  const { result, webgl, request } = capture;
  const { width, height, foureyes, gray_control_data_url: gray } = result;
  const [source, setSource] = useState<"gray" | "webgl">(gray ? "gray" : "webgl");
  const [layer, setLayer] = useState<"original" | "xray" | "mitigated">("original");
  const [boxes, setBoxes] = useState(false);
  const [position, setPosition] = useState(50);
  const [url, setUrl] = useState("");
  useEffect(() => {
    const next = URL.createObjectURL(webgl);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [webgl]);
  const controlFrame = useMemo(
    () => ({ ...result, models: result.gray_models, foureyes: null }),
    [result],
  );
  const compareGray = source === "gray" && !!gray;
  const rightLabel = compareGray ? "Mid-gray control" : "Real-time WebGL";
  const mitigated = layer === "mitigated" && foureyes?.mitigated_data_url;
  const leftLabel = mitigated
    ? "Mitigated"
    : request.surface_mode === "gray_control" || !request.patch_id
      ? "OptiX gray"
      : "OptiX patched";
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <SegmentedControl
          aria-label="Compare OptiX with"
          value={source}
          onValueChange={setSource}
          options={[
            { value: "gray", label: "Mid-gray control", disabled: !gray },
            { value: "webgl", label: "Real-time WebGL" },
          ]}
        />
        <div className="flex flex-wrap items-center gap-3">
          {!!result.models.length && (
            <Switch size="sm" label="YOLO boxes" checked={boxes} onCheckedChange={setBoxes} />
          )}
          {foureyes && (
            <SegmentedControl
              aria-label="Foureyes v13 layer"
              value={layer}
              onValueChange={setLayer}
              options={[
                { value: "original", label: "Original" },
                { value: "xray", label: "X-ray", disabled: !foureyes.heatmap_data_url },
                { value: "mitigated", label: "Mitigated", disabled: !foureyes.mitigated_data_url },
              ]}
            />
          )}
        </div>
      </div>
      <div
        className="@container relative isolate mx-auto select-none overflow-hidden rounded-card bg-neutral-950"
        style={{ aspectRatio: width / height, width: `min(100%, ${(width / height) * 55}dvh)` }}
      >
        <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${position}%)` }}>
          <img
            alt={rightLabel}
            src={compareGray ? gray : url || undefined}
            draggable={false}
            className="size-full object-contain"
          />
          {compareGray && boxes && <VisionOverlay frame={controlFrame} summary={false} />}
        </div>
        <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
          <img
            alt={leftLabel}
            src={mitigated || result.image_data_url}
            draggable={false}
            className="size-full"
          />
          <VisionOverlay
            frame={result}
            boxes={boxes}
            opacity={layer === "xray" ? 0.7 : 0}
            summary={false}
          />
        </div>
        {position > 28 && <span className={`${caption} left-3`}>{leftLabel}</span>}
        {position < 68 && (
          <span className={`${caption} right-3 @max-[320px]:top-auto @max-[320px]:bottom-3`}>
            {rightLabel}
          </span>
        )}
        <input
          type="range"
          aria-label="Comparison divider"
          aria-valuetext={`${position}% ${leftLabel}`}
          min={0}
          max={100}
          step={0.1}
          value={position}
          onChange={(e) => setPosition(e.currentTarget.valueAsNumber)}
          className="peer absolute inset-0 m-0 size-full cursor-ew-resize touch-pan-y opacity-0"
        />
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_5px_#0006]"
          style={{ left: `${position}%` }}
        />
        <span
          className="pointer-events-none absolute top-1/2 grid size-9 -translate-1/2 place-items-center rounded-full bg-white text-neutral-900 shadow-md peer-focus-visible:ring-4 peer-focus-visible:ring-primary peer-active:scale-110 motion-safe:transition-transform"
          style={{ left: `clamp(1.5rem, ${position}%, 100% - 1.5rem)` }}
        >
          <ArrowLeftRight className="size-5" />
        </span>
      </div>
    </>
  );
}

function Metrics({ result }: { result: StudioPathTraceResponse }) {
  return (
    <div className="mt-4 flex flex-wrap items-start justify-between gap-4 text-label">
      {result.models.length > 0 && (
        <div className="min-w-0 flex-1 basis-[27rem] overflow-x-auto">
          <table className="w-full whitespace-nowrap text-right tabular-nums [&_th]:font-medium [&_td]:py-1 [&_th]:pb-1 [&_th]:pr-3 [&_td]:pr-3">
            <thead className="text-fg-muted">
              <tr>
                <th className="text-left">Model</th>
                <th title="Person confidence on the poster">Poster conf.</th>
                <th>People</th>
                <th>Gray conf.</th>
                <th>Gray people</th>
              </tr>
            </thead>
            <tbody>
              {result.models.map((row) => {
                const control = result.gray_models.find((m) => m.model === row.model);
                return (
                  <tr key={row.model} className="border-line/60 border-t">
                    <td className="text-left">
                      <ModelLabel model={row.model} />
                    </td>
                    <td>{row.on_poster_conf.toFixed(2)}</td>
                    <td>{row.person_count}</td>
                    <td>{control?.on_poster_conf.toFixed(2) ?? "–"}</td>
                    <td>{control?.person_count ?? "–"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {result.foureyes && (
        <div className="grid gap-1.5">
          <span className="text-fg-muted">Foureyes v13 · Score / threshold</span>
          <Verdict result={result.foureyes} />
        </div>
      )}
    </div>
  );
}

function Samples({ value, onChange }: { value: number; onChange: (n: number) => void }) {
  return (
    <SegmentedControl
      size="sm"
      aria-label="Path-trace samples per pixel"
      value={String(value)}
      onValueChange={(v) => onChange(Number(v))}
      options={["32", "64", "128"].map((value) => ({ value, label: value }))}
    />
  );
}

export function usePathTrace(onPathTrace: StudioViewProps["onPathTrace"]) {
  const [capture, setCapture] = useState<Capture | null>(null);
  const [spp, setSpp] = useState(32);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);
  const inFlight = useRef(false);
  useEffect(
    () => () => {
      ++generation.current;
    },
    [],
  );

  async function run(request: StudioPathTraceRequest, getFrame: () => Promise<Blob>) {
    if (inFlight.current) return;
    const id = ++generation.current;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    try {
      const webgl = await getFrame();
      if (id !== generation.current) return;
      const result = await onPathTrace(request);
      if (id === generation.current) setCapture({ request, webgl, result });
    } catch (cause) {
      if (id === generation.current) setError(errorMessage(cause));
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  function render(
    engine: StudioEngineHandle | null,
    container: HTMLElement | null,
    scene: StudioSceneState,
    patchId: string | null,
    models: string[],
    defense: boolean,
  ) {
    if (!engine || !container?.clientWidth || !container.clientHeight || inFlight.current) return;
    const ratio = container.clientWidth / container.clientHeight;
    const width = Math.max(320, Math.min(1280, Math.round(1024 * ratio)));
    const height = Math.max(240, Math.min(1024, Math.round(width / ratio)));
    void run(
      {
        patch_id: patchId,
        world_id: scene.worldId,
        mount_id: scene.mountId,
        lighting_id: scene.lightingId,
        surface_mode: scene.surfaceMode,
        physical_side_cm: scene.physicalSideCm,
        bow_cm: scene.bowCm,
        tilt_deg: scene.tiltDeg,
        sun_elevation_deg: scene.sunElevationDeg,
        sun_azimuth_deg: scene.sunAzimuthDeg,
        sun_intensity: scene.sunIntensity,
        kelvin: scene.kelvin,
        exposure: scene.exposure,
        camera: structuredClone(engine.getCameraPose()),
        width,
        height,
        spp,
        include_gray_control: scene.surfaceMode !== "gray_control",
        run_foureyes: defense,
        eval_models: models,
      },
      () => engine.captureFrameBlob(1280, 0.98),
    );
  }

  const samples = (
    <div className="flex items-center justify-between gap-2 text-fg-muted text-label">
      Path-trace SPP <Samples value={spp} onChange={setSpp} />
    </div>
  );
  const notice = error && (
    <StatusNotice
      title="Path trace failed"
      tone="danger"
      description={error}
      onDismiss={() => setError(null)}
    />
  );
  const dialog = capture && (
    <PathTraceModal
      capture={capture}
      busy={busy}
      spp={spp}
      onSamples={setSpp}
      onClose={() => {
        ++generation.current;
        setCapture(null);
        setError(null);
      }}
      onRender={() => void run({ ...capture.request, spp }, async () => capture.webgl)}
      notice={notice}
    />
  );
  return { render, samples, notice: !capture && notice, dialog, busy, open: !!capture };
}

export function PathTraceModal({
  capture,
  busy,
  spp,
  onSamples,
  onClose,
  onRender,
  notice,
}: {
  capture: Capture;
  busy: boolean;
  spp: number;
  onSamples: (n: number) => void;
  onClose: () => void;
  onRender: () => void;
  notice: React.ReactNode;
}) {
  const { result } = capture;
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent className="max-w-[68rem]">
        <DialogHeader>
          <DialogTitle>OptiX path trace</DialogTitle>
          <DialogDescription className="tabular-nums">
            Mitsuba 3 + NVIDIA OptiX · {result.width} × {result.height} · {result.spp} SPP ·{" "}
            {Math.round(result.render_ms).toLocaleString()} ms
          </DialogDescription>
        </DialogHeader>
        <DialogBody>
          <Compare capture={capture} />
          <Metrics result={result} />
          {notice}
        </DialogBody>
        <DialogFooter className="flex-wrap">
          <Button
            variant="ghost"
            className="mr-auto"
            nativeButton={false}
            render={<a href={result.image_data_url} download={`optix-${result.spp}spp.png`} />}
          >
            <Download /> Download PNG
          </Button>
          <span className="text-fg-muted text-label">SPP</span>
          <Samples value={spp} onChange={onSamples} />
          <Button
            variant="primary"
            status={busy ? "pending" : "idle"}
            pendingLabel="Rendering"
            onClick={onRender}
          >
            <Refresh /> Re-render
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function renderControls(
  trace: ReturnType<typeof usePathTrace>,
  engine: StudioEngineHandle | null,
  container: RefObject<HTMLDivElement | null>,
  scene: StudioSceneState,
  patchId: string | null,
  vision: ReturnType<typeof useVision>,
  blocked: boolean,
  change: (delta: Partial<StudioSceneState>) => void,
) {
  function render() {
    trace.render(engine, container.current, scene, patchId, vision.models, vision.defense);
  }
  const action = (short: boolean) => (
    <Button variant="primary" disabled={blocked} onClick={render} title="Render OptiX path trace">
      {trace.busy ? <Spinner /> : <Aperture />}
      {trace.busy ? (
        "Rendering…"
      ) : short ? (
        <span>
          {" "}
          <span className="@max-[540px]:sr-only">Path-trace </span>OptiX
        </span>
      ) : (
        "Render OptiX path trace"
      )}
    </Button>
  );

  const renderer = (
    <section className="grid gap-2 px-4 py-3">
      <h2 className="font-medium text-label text-fg">Renderer quality</h2>
      <SegmentedControl
        aria-label="Renderer quality"
        fullWidth
        size="sm"
        value={scene.quality}
        onValueChange={(quality) => change({ quality })}
        options={[
          { value: "ultra", label: "Ultra" },
          { value: "balanced", label: "Balanced" },
          { value: "fast", label: "Fast" },
        ]}
      />
      {trace.samples}
      {action(false)}
    </section>
  );
  return { action, renderer };
}

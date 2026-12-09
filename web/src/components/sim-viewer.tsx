import { cn, Pill, Spinner, StatusNotice, Switch } from "@neel-ui/react";
import { useEffect, useRef, useState } from "react";
import { renderSim } from "../api/client";
import type { Detection, Patch, RenderResponse } from "../api/schema";
import { errorMessage } from "../hooks/use-resource";
import { formatMs, humanize, MOUNT_LABELS, pngDataUrl } from "../lib/format";
import { FpiBenchTable } from "./fpi-bench";
import { Frame, FrameEmpty, ZoomImage } from "./media";
import { DEFAULT_SIM_SETTINGS, SimControls, type SimSettings, withStaging } from "./sim-controls";

const MAX_PILLS = 6;

type RenderState =
  | { readonly status: "idle" }
  | { readonly status: "rendering"; readonly previous: RenderResponse | null }
  | { readonly status: "done"; readonly result: RenderResponse }
  | {
      readonly status: "error";
      readonly message: string;
      readonly previous: RenderResponse | null;
    };

const lastResult = (state: RenderState) =>
  state.status === "done"
    ? state.result
    : state.status === "rendering" || state.status === "error"
      ? state.previous
      : null;

function useSimRender() {
  const [state, setState] = useState<RenderState>({ status: "idle" });
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  const render = async (patchId: string, settings: SimSettings) => {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    const previous = lastResult(state);
    setState({ status: "rendering", previous });

    try {
      const result = await renderSim(
        {
          patch_id: patchId,
          world_scene: settings.worldScene,
          character: settings.character,
          surface_type: settings.surfaceType,
          lighting: settings.lighting,
          distance_m: settings.distanceM,
          azimuth_deg: settings.azimuthDeg,
          elevation_deg: settings.elevationDeg,
          spp: Number(settings.spp),
          model: settings.model,
          seed: settings.seed,
          staging: settings.staging,
          mount: settings.mount,
        },
        current.signal,
      );
      if (!current.signal.aborted) setState({ status: "done", result });
    } catch (cause) {
      if (current.signal.aborted) return;
      setState({ status: "error", message: errorMessage(cause), previous });
    }
  };

  const dismiss = () =>
    setState((now) =>
      now.status === "error" && now.previous
        ? { status: "done", result: now.previous }
        : now.status === "error"
          ? { status: "idle" }
          : now,
    );

  return { state, render, dismiss };
}

function DetectionPills({
  detections,
  target,
}: {
  readonly detections: readonly Detection[];
  readonly target: string | null;
}) {
  if (detections.length === 0) {
    return (
      <p>
        <Pill size="sm" face="code">
          No detections
        </Pill>
      </p>
    );
  }

  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  const hidden = sorted.length - MAX_PILLS;

  return (
    <ul aria-label="Detections" className="flex flex-wrap gap-1">
      {sorted.slice(0, MAX_PILLS).map((detection) => (
        <li key={`${detection.class_id}-${detection.x1}-${detection.y1}-${detection.confidence}`}>
          <Pill size="sm" face="code" tone={detection.class_name === target ? "accent" : "neutral"}>
            {detection.class_name} {detection.confidence.toFixed(2)}
          </Pill>
        </li>
      ))}
      {hidden > 0 ? (
        <li>
          <Pill size="sm" face="code">
            +{hidden}
          </Pill>
        </li>
      ) : null}
    </ul>
  );
}

interface PaneProps {
  readonly label: string;
  readonly raw: string | null;
  readonly annotated: string | null;
  readonly overlays: boolean;
  readonly rendering: boolean;
  readonly detections: readonly Detection[] | null;
  readonly target: string | null;
}

function Pane({ label, raw, annotated, overlays, rendering, detections, target }: PaneProps) {
  const layer =
    "absolute inset-0 size-full object-contain transition-opacity duration-200 ease-out motion-reduce:transition-none";

  return (
    <figure className="flex min-w-0 flex-col gap-2">
      <Frame className="relative aspect-square">
        {raw && annotated ? (
          <>
            <img
              src={raw}
              alt={`${label} render`}
              draggable={false}
              className={cn(layer, overlays && "opacity-0")}
            />
            <img
              src={annotated}
              alt={`${label} render with YOLO boxes`}
              draggable={false}
              className={cn(layer, !overlays && "opacity-0")}
            />
          </>
        ) : (
          <FrameEmpty label={rendering ? "" : "Not rendered"} />
        )}
        {rendering ? (
          <div className="absolute inset-0 grid place-items-center bg-canvas/40 backdrop-blur-[1px]">
            <Spinner size="md" label="Rendering" />
          </div>
        ) : null}
      </Frame>
      <figcaption className="flex flex-col gap-1.5">
        <span className="text-fg-muted text-meta">{label}</span>
        {detections ? <DetectionPills detections={detections} target={target} /> : null}
      </figcaption>
    </figure>
  );
}

interface SimViewerProps {
  readonly patches: readonly Patch[];
  readonly patchId: string | null;
  readonly onPatchChange: (patchId: string) => void;
  readonly offline: boolean;
}

const stagingFor = (patch: Patch | null) => (patch?.mode === "fpi" ? "poster" : "agent");

export function SimViewer({ patches, patchId, onPatchChange, offline }: SimViewerProps) {
  const patch = patches.find((item) => item.id === patchId) ?? null;
  const [settings, setSettings] = useState(() =>
    withStaging(DEFAULT_SIM_SETTINGS, stagingFor(patch)),
  );
  const [stagedPatchId, setStagedPatchId] = useState(patchId);
  const [overlays, setOverlays] = useState(true);
  const { state, render, dismiss } = useSimRender();
  const result = lastResult(state);
  const rendering = state.status === "rendering";
  const target = patch?.target_class ?? null;
  const posterResult = result?.staging === "poster";

  if (patchId !== stagedPatchId) {
    setStagedPatchId(patchId);
    setSettings((current) => withStaging(current, stagingFor(patch)));
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[300px_minmax(0,1fr)] lg:gap-8">
      <aside className="lg:sticky lg:top-20 lg:self-start">
        <SimControls
          patches={patches}
          patchId={patchId}
          onPatchChange={onPatchChange}
          settings={settings}
          onSettingsChange={setSettings}
          rendering={rendering}
          blocked={offline}
          onRender={() => (patchId ? void render(patchId, settings) : undefined)}
        />
      </aside>
      <section aria-label="Render stage" className="flex min-w-0 flex-col gap-5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="font-medium text-body">{patch ? humanize(patch.preset) : "No patch"}</h2>
          {result ? (
            <Pill face="code" size="sm">
              {formatMs(result.elapsed_ms)}
            </Pill>
          ) : null}
          {result ? (
            <Pill face="code" size="sm">
              {result.spp} spp · {result.model.replace(".pt", "")}
            </Pill>
          ) : null}
          {result && posterResult ? (
            <Pill face="code" size="sm">
              Poster · {MOUNT_LABELS[result.mount]}
            </Pill>
          ) : null}
          <div className="flex-1" />
          <Switch
            size="sm"
            label="YOLO Overlays"
            checked={overlays}
            onCheckedChange={setOverlays}
          />
        </div>
        {state.status === "error" ? (
          <StatusNotice
            tone="danger"
            title="Render failed"
            description={state.message}
            onDismiss={dismiss}
          />
        ) : null}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Pane
            label={posterResult ? "Gray Poster Control" : "Clean"}
            raw={result ? pngDataUrl(result.clean_image_b64) : null}
            annotated={result ? pngDataUrl(result.clean_annotated_b64) : null}
            overlays={overlays}
            rendering={rendering}
            detections={result?.clean_detections ?? null}
            target={target}
          />
          <Pane
            label={posterResult ? "Patch Poster" : "3D Patched"}
            raw={result ? pngDataUrl(result.patched_image_b64) : null}
            annotated={result ? pngDataUrl(result.patched_annotated_b64) : null}
            overlays={overlays}
            rendering={rendering}
            detections={result?.patched_detections ?? null}
            target={target}
          />
        </div>
        {patch && settings.staging === "poster" && patch.fpi_bench.length > 0 ? (
          <div className="border-line border-t pt-4">
            <FpiBenchTable benches={patch.fpi_bench} />
          </div>
        ) : null}
        {patch && (patch.grid_url || patch.full_world_grid_url) ? (
          <section
            aria-label="Proof pack"
            className="flex flex-col gap-2 border-line border-t pt-4"
          >
            <h3 className="text-fg-muted text-label">Proof pack</h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <ZoomImage src={patch.grid_url} title="3D Grid" />
              <ZoomImage src={patch.full_world_grid_url} title="Full 3D World Grid" />
            </div>
          </section>
        ) : null}
      </section>
    </div>
  );
}

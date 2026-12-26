import {
  Camera,
  Focus,
  PanelLeft,
  PanelRight,
  Refresh,
  Scan,
  ShieldCheck,
  ShieldOne,
} from "@mynaui/icons-react";
import { Button, cn, SegmentedControl, Spinner, Switch } from "@neel-ui/react";
import {
  memo,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import type {
  StudioCameraPose,
  StudioDetectFrameResponse,
  StudioFoureyesResult,
  StudioModelResult,
} from "../../api/studio3d-schema";
import { errorMessage } from "../../hooks/use-resource";
import type { StudioEngineHandle, StudioLoadState, StudioSceneState } from "./studio-types";
import type { StudioViewProps } from "./studio-view";

export const rangeClass =
  "cursor-pointer appearance-none bg-[linear-gradient(var(--color-edge-strong),var(--color-edge-strong))] bg-size-[100%_3px] bg-center bg-no-repeat [&::-webkit-slider-thumb]:size-2.5 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-fg [&::-webkit-slider-thumb]:shadow-sm";
function modelName(model: string) {
  return model.replace(/\.pt$/, "");
}

function modelColor(model: string) {
  switch (modelName(model)) {
    case "yolo11n":
      return "#34d399";
    case "yolov8n":
      return "#fbbf24";
    case "yolo11m":
      return "#38bdf8";
    default:
      return "#c4b5fd";
  }
}

export function ModelLabel({ model }: { model: string }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span className="size-2 rounded-full" style={{ backgroundColor: modelColor(model) }} />
      {modelName(model)}
    </span>
  );
}

export function Verdict({ result }: { result: StudioFoureyesResult }) {
  const Icon = result.flagged ? ShieldOne : ShieldCheck;
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 tabular-nums">
      <span className="inline-flex items-center gap-1 font-medium">
        <Icon className={cn("size-4", result.flagged ? "text-amber-400" : "text-emerald-400")} />
        {result.flagged ? "Patch detected" : "Clean"}
      </span>
      <span className="opacity-80" title={`Score ${result.score}, threshold ${result.threshold}`}>
        {result.score.toFixed(2)} / {result.threshold.toFixed(2)}
      </span>
    </div>
  );
}

type Frame = Pick<StudioDetectFrameResponse, "width" | "height" | "models" | "foureyes">;

function drawBoxes(canvas: HTMLCanvasElement, frame: Frame) {
  const { clientWidth: w, clientHeight: h } = canvas;
  const ctx = canvas.getContext("2d");
  if (!ctx || !w || !h || !frame.width || !frame.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.scale(dpr, dpr);
  ctx.font = `500 12px ${getComputedStyle(canvas).fontFamily}`;
  ctx.lineWidth = 2;
  const sx = w / frame.width;
  const sy = h / frame.height;
  const labels: { x: number; y: number; width: number; color: string; text: string }[] = [];
  for (const { model, detections } of frame.models) {
    const color = modelColor(model);
    ctx.strokeStyle = color;
    for (const box of detections) {
      const left = box.x1 * sx;
      const top = box.y1 * sy;
      ctx.strokeRect(left, top, (box.x2 - box.x1) * sx, (box.y2 - box.y1) * sy);
      const text = `${box.class_name} ${box.confidence.toFixed(2)}`;
      const width = Math.ceil(ctx.measureText(text).width) + 12;
      const x = Math.max(0, Math.min(left, w - width));
      // Several models often see the same person. Stack their labels in the nearest free rows.
      for (let row = 0; row < 12; row++) {
        const y = Math.round(top) + (row % 2 ? 2 + Math.floor(row / 2) * 22 : -21 - row * 11);
        if (y < 0 || y + 19 > h) continue;
        if (
          labels.some((l) => Math.abs(y - l.y) < 21 && l.x < x + width + 2 && x < l.x + l.width + 2)
        )
          continue;
        labels.push({ x, y, width, color, text });
        break;
      }
    }
  }
  for (const { x, y, width, color, text } of labels) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, width, 19, 5);
    ctx.fill();
    ctx.fillStyle = "#101418";
    ctx.fillText(text, x + 6, y + 14);
  }
}

function Summary({ models, foureyes }: Frame) {
  return (
    <div className="absolute top-3 right-3 flex max-w-[calc(100%-1.5rem)] flex-col gap-1.5 rounded-xl bg-black/70 px-3 py-2 text-meta text-white tabular-nums backdrop-blur-sm @max-[480px]:top-12">
      {foureyes && <Verdict result={foureyes} />}
      {models.map(({ model, person_count, detections }: StudioModelResult) => (
        <div key={model} className="flex items-center justify-between gap-3">
          <ModelLabel model={model} />
          <span>
            {person_count} {person_count === 1 ? "person" : "people"} ·{" "}
            {detections.length ? Math.max(...detections.map((d) => d.confidence)).toFixed(2) : "–"}
          </span>
        </div>
      ))}
    </div>
  );
}

export const VisionOverlay = memo(function VisionOverlay({
  frame,
  boxes = true,
  opacity = 0.65,
  summary = true,
}: {
  frame: Frame;
  boxes?: boolean;
  opacity?: number;
  summary?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const canvas = ref.current;
    if (!canvas || !boxes) return;
    const draw = () => drawBoxes(canvas, frame);
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [frame, boxes]);
  const heatmap = frame.foureyes?.heatmap_data_url;
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      {heatmap && opacity > 0 && (
        <img
          src={heatmap}
          alt=""
          className="absolute inset-0 size-full mix-blend-screen"
          style={{ opacity }}
        />
      )}
      {boxes && <canvas ref={ref} className="absolute inset-0 size-full" />}
      {summary && (frame.models.length > 0 || frame.foureyes) && <Summary {...frame} />}
    </div>
  );
});

export function useVision(
  engine: StudioEngineHandle | null,
  container: RefObject<HTMLElement | null>,
  available: string[],
  onDetectFrame: StudioViewProps["onDetectFrame"],
  paused: boolean,
) {
  const [live, setLive] = useState(false);
  const [models, setModels] = useState(available);
  const [defense, setDefense] = useState(true);
  const [opacity, setOpacity] = useState(65);
  const [frame, setFrame] = useState<StudioDetectFrameResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);
  const version = useRef(0);
  const snapPose = useRef<StudioCameraPose | null>(null);
  const enabled = models.length > 0 || defense;
  const invalidate = useCallback(() => {
    ++version.current;
    snapPose.current = null;
    setFrame(null);
  }, []);

  const checkPose = useCallback(
    (pose: StudioCameraPose) => {
      const previous = snapPose.current;
      if (!previous) return;
      if (
        previous.vfov_deg !== pose.vfov_deg ||
        previous.position.some((n, i) => Math.abs(n - (pose.position[i] ?? 0)) > 0.001) ||
        previous.target.some((n, i) => Math.abs(n - (pose.target[i] ?? 0)) > 0.001)
      )
        invalidate();
    },
    [invalidate],
  );
  const snap = useCallback(async () => {
    if (
      !engine ||
      paused ||
      !enabled ||
      inFlight.current ||
      !container.current?.clientWidth ||
      document.hidden
    )
      return;
    const id = version.current;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    try {
      snapPose.current = live ? null : engine.getCameraPose();
      const blob = await engine.captureFrameBlob(960, 0.94);
      if (id !== version.current) return;
      const next = await onDetectFrame(blob, models, defense);
      if (id === version.current) setFrame(next);
    } catch (cause) {
      if (id === version.current) {
        setError(errorMessage(cause));
        setLive(false);
      }
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }, [engine, container, enabled, models, defense, onDetectFrame, paused, live]);

  useEffect(() => {
    invalidate();
    const scanning = live && !paused && enabled;
    if (scanning) void snap();
    const timer = scanning ? window.setInterval(snap, 500) : undefined;
    return () => {
      window.clearInterval(timer);
      ++version.current;
    };
  }, [live, paused, enabled, snap, invalidate]);

  const switchClass = "flex-row-reverse justify-between **:data-[slot=label]:text-label";
  const controls = (
    <>
      <Switch
        size="sm"
        className={switchClass}
        label="Live YOLO scan"
        checked={live}
        disabled={!enabled}
        onCheckedChange={setLive}
      />
      {available.map((model) => {
        const active = models.includes(model);
        return (
          <Switch
            key={model}
            size="sm"
            className={switchClass}
            label={<ModelLabel model={model} />}
            checked={active}
            disabled={active && models.length === 1 && !defense}
            onCheckedChange={(on) =>
              setModels(on ? [...models, model] : models.filter((m) => m !== model))
            }
          />
        );
      })}
      <Switch
        size="sm"
        className={switchClass}
        label="Foureyes v13 X-ray"
        checked={defense}
        disabled={!models.length}
        onCheckedChange={setDefense}
      />
      {defense && (
        <label className="flex items-center gap-2 text-fg-muted text-meta">
          Opacity
          <input
            type="range"
            min={0}
            max={100}
            className={cn(rangeClass, "h-4 min-w-0 flex-1")}
            value={opacity}
            onChange={(e) => setOpacity(e.currentTarget.valueAsNumber)}
          />
          <span className="w-9 text-right tabular-nums">{opacity}%</span>
        </label>
      )}
    </>
  );
  const overlay = frame && <VisionOverlay frame={frame} opacity={opacity / 100} />;
  return {
    live,
    setLive,
    models,
    defense,
    busy,
    snap,
    invalidate,
    checkPose,
    error,
    setError,
    enabled,
    controls,
    overlay,
  };
}

export function ViewportDock({
  scene,
  change,
  reset,
  vision,
  blocked,
  left,
  right,
  toggleLeft,
  toggleRight,
  children,
}: {
  scene: StudioSceneState;
  change: (value: Partial<StudioSceneState>) => void;
  reset: () => void;
  vision: ReturnType<typeof useVision>;
  blocked: boolean;
  left: boolean;
  right: boolean;
  toggleLeft: () => void;
  toggleRight: () => void;
  children: React.ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const turn = () => change({ cameraMode: "orbit", turntable: !scene.turntable });
  const snap = () => void vision.snap();
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.defaultPrevented ||
        e.repeat ||
        e.altKey ||
        e.metaKey ||
        e.ctrlKey ||
        !ref.current?.clientWidth
      )
        return;
      if (
        e.target instanceof HTMLElement &&
        (e.target.isContentEditable ||
          e.target.closest("input,textarea,select,[role=dialog],[role=textbox]"))
      )
        return;
      if (
        e.code === "Space" &&
        e.target instanceof Element &&
        e.target.closest("button,a,[role=button]")
      )
        return;
      switch (e.code) {
        case "KeyR":
          reset();
          break;
        case "KeyT":
          turn();
          break;
        case "Space":
          snap();
          break;
        case "BracketLeft":
          toggleLeft();
          break;
        case "BracketRight":
          toggleRight();
          break;
        default:
          return;
      }
      e.preventDefault();
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  return (
    <div
      ref={ref}
      className="absolute bottom-4 left-1/2 flex w-max max-w-[calc(100%-1rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-1 rounded-xl bg-panel/95 p-1.5 shadow-lg ring-1 ring-line/60 backdrop-blur-lg"
    >
      <Button
        aria-expanded={left}
        aria-label="Patch library"
        title="Patch library"
        variant="ghost"
        size="icon"
        onClick={toggleLeft}
      >
        <PanelLeft />
      </Button>
      <SegmentedControl
        aria-label="Camera mode"
        value={scene.cameraMode}
        options={[
          { value: "orbit", label: "Orbit" },
          { value: "freeroam", label: "Free-roam" },
        ]}
        onValueChange={(cameraMode) => change({ cameraMode, turntable: false })}
      />
      <Button
        variant="ghost"
        size="icon"
        aria-label="Turntable"
        title="Turntable (T)"
        aria-pressed={scene.turntable}
        className="aria-pressed:bg-accent-soft aria-pressed:text-input"
        onClick={turn}
      >
        <Refresh />
      </Button>
      <Button
        variant="ghost"
        size="icon"
        aria-label="Reset camera"
        title="Reset camera (R)"
        onClick={reset}
      >
        <Focus />
      </Button>
      <Button
        variant="ghost"
        aria-label="Live Detect"
        title="Live Detect"
        disabled={!vision.enabled}
        aria-pressed={vision.live}
        className="text-fg-secondary hover:text-fg aria-pressed:bg-accent-soft aria-pressed:text-input"
        onClick={() => vision.setLive(!vision.live)}
      >
        <Scan />
        <span className="@max-[685px]:sr-only">Live Detect</span>
      </Button>
      <Button
        variant="ghost"
        aria-label="Snap Detect"
        title="Snap Detect (Space)"
        disabled={blocked || vision.busy || !vision.enabled}
        className="text-fg-secondary hover:text-fg"
        onClick={snap}
      >
        {vision.busy && !vision.live ? <Spinner /> : <Camera />}
        <span className="@max-[685px]:sr-only">Snap Detect</span>
      </Button>
      {children}
      <Button
        aria-expanded={right}
        aria-label="Inspector"
        title="Inspector"
        variant="ghost"
        size="icon"
        onClick={toggleRight}
      >
        <PanelRight />
      </Button>
    </div>
  );
}

export function ViewportStatus({
  stats,
  load,
}: {
  stats: RefObject<HTMLSpanElement | null>;
  load: StudioLoadState | null;
}) {
  const pill =
    "pointer-events-none absolute rounded-full bg-black/65 px-3 py-1.5 text-meta text-white tabular-nums backdrop-blur-sm";
  return (
    <>
      <span ref={stats} className={cn(pill, "top-3 left-3 empty:hidden")} />
      {load?.loading && (
        <div
          className={cn(
            pill,
            "bottom-24 left-1/2 flex -translate-x-1/2 items-center gap-2 whitespace-nowrap",
          )}
        >
          <Spinner />
          {load.label}
          {load.progress !== null && ` ${Math.round(load.progress * 100)}%`}
        </div>
      )}
    </>
  );
}

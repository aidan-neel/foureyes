import {
  ArrowCounterClockwise,
  ArrowsClockwise,
  Scan,
  SlidersHorizontal,
} from "@phosphor-icons/react";
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import { getPhotorealCatalog, getStudio3DCatalog } from "../../api/client";
import type { Catalog } from "../../api/photoreal-schema";
import type { StudioCatalog } from "../../api/studio3d-schema";
import { useResource } from "../../hooks/use-resource";
import { cx } from "../../lib/cx";
import { useIsPhone } from "../../lib/use-media";
import { Button, IconButton } from "../ui/button";
import { SwitchField } from "../ui/fields";
import { Segmented } from "../ui/segmented";
import { Sheet } from "../ui/sheet";
import { Loaded, Notice, Spinner } from "../ui/status";
import { PathTraceDialog } from "./path-trace-dialog";
import { firstScene, type SceneSettings, wallFirst } from "./presets";
import { ScenePanel } from "./scene-panel";
import type { StudioTelemetry } from "./studio-types";
import { useEngine } from "./use-engine";
import { usePathTrace } from "./use-path-trace";
import { useShortcuts } from "./use-shortcuts";
import { useVision } from "./use-vision";
import { VisionOverlay, visionText } from "./vision-overlay";

const CAMERAS = [
  { value: "orbit", label: "Orbit" },
  { value: "freeroam", label: "Walk" },
] as const;

const telemetryText = ({ distanceM, vfovDeg, fps }: StudioTelemetry) =>
  `${distanceM.toFixed(1)} m   ${Math.round(vfovDeg)}° lens   ${Math.round(fps)} FPS`;

interface StudioProps {
  readonly catalog: StudioCatalog;
  readonly gallery: Catalog;
}

function Studio({ catalog, gallery }: StudioProps) {
  const isPhone = useIsPhone();
  const patches = useMemo(() => wallFirst(gallery.patches), [gallery]);
  const [patch, setPatch] = useState(patches[0] ?? null);
  const [settings, setSettings] = useState<SceneSettings>(() =>
    firstScene(catalog, patches.length > 0),
  );
  const [shown, setShown] = useState(catalog.eval_models[0] ?? "");
  const [heatmap, setHeatmap] = useState(0.65);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const telemetry = useRef<HTMLSpanElement>(null);
  const checkPose = useRef<(pose: StudioTelemetry["cameraPose"]) => void>(() => {});
  const forget = useRef(() => {});

  const onTelemetry = useCallback((next: StudioTelemetry) => {
    checkPose.current(next.cameraPose);
    if (telemetry.current) telemetry.current.textContent = telemetryText(next);
  }, []);
  const onResize = useCallback(() => forget.current(), []);
  const { engine, load, failure } = useEngine(container, catalog, { onTelemetry, onResize });

  const trace = usePathTrace();
  const blocked = !engine || !!failure || !!load?.loading || trace.busy || trace.capture !== null;
  const vision = useVision({ engine, container, models: catalog.eval_models, paused: blocked });
  const { invalidate } = vision;
  checkPose.current = vision.checkPose;
  forget.current = invalidate;

  const change = (next: Partial<SceneSettings>) =>
    setSettings((current) => ({ ...current, ...next }));

  useLayoutEffect(() => {
    invalidate();
    engine?.applyState({ ...settings, patchImageUrl: patch?.image_url ?? null });
  }, [settings, patch, engine, invalidate]);

  const reset = () => {
    invalidate();
    engine?.resetCamera();
  };
  const turn = () => change({ cameraMode: "orbit", turntable: !settings.turntable });
  const render = () => {
    if (!engine || !container.current || blocked) return;
    trace.render({
      engine,
      container: container.current,
      scene: settings,
      patchId: patch?.id ?? null,
      models: catalog.eval_models,
      defense: vision.defense,
    });
  };
  useShortcuts(container, { KeyR: reset, KeyT: turn, Space: vision.detect });

  const text = visionText(vision);
  const cameras = (
    <Segmented
      label="Camera"
      options={CAMERAS}
      value={settings.cameraMode}
      onChange={(cameraMode) => change({ cameraMode, turntable: false })}
    />
  );
  const cameraButtons = (
    <>
      <IconButton
        icon={ArrowsClockwise}
        label="Turntable"
        keys="T"
        side="top"
        aria-pressed={settings.turntable}
        onClick={turn}
      />
      <IconButton
        icon={ArrowCounterClockwise}
        label="Reset view"
        keys="R"
        side="top"
        onClick={reset}
      />
    </>
  );
  const renderButton = (
    <Button variant="key" disabled={blocked} onClick={render}>
      {trace.busy ? `Rendering ${trace.seconds} s` : "Path trace"}
    </Button>
  );
  const panel = (
    <ScenePanel
      catalog={catalog}
      patches={patches}
      patch={patch}
      onPatch={setPatch}
      scene={settings}
      onChange={change}
      vision={vision}
      shown={shown}
      onShow={setShown}
      heatmap={heatmap}
      onHeatmap={setHeatmap}
      trace={trace}
    />
  );

  return (
    <div className="flex h-full">
      <section aria-label="Scene" className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-11 shrink-0 items-center justify-between gap-4 border-b border-line px-4 touch:h-12 max-md:h-13 max-md:pr-2 max-md:pl-5">
          <h1
            role="status"
            className="flex items-center gap-2 text-title font-semibold max-md:text-[17px]"
          >
            {vision.frame?.foureyes ? (
              <span
                aria-hidden="true"
                className={cx(
                  "size-2 rounded-full transition-colors duration-200",
                  vision.frame.foureyes.flagged ? "bg-patch" : "bg-brand",
                )}
              />
            ) : null}
            <span
              key={text}
              className={cx("fade-in", vision.frame?.foureyes?.flagged && "text-patch-ink")}
            >
              {text}
            </span>
          </h1>
          <div className="flex items-center gap-3">
            {isPhone ? null : cameras}
            <IconButton
              icon={SlidersHorizontal}
              label="Options"
              className="md:hidden"
              onClick={() => setOptionsOpen(true)}
            />
          </div>
        </header>
        <div className="relative isolate min-h-0 flex-1 overflow-hidden bg-stage">
          <div ref={container} className="absolute inset-0 touch-none" />
          <VisionOverlay vision={vision} shown={shown} heatmap={heatmap} />
          {load?.loading ? (
            <div className="fade-in absolute inset-0 grid place-items-center bg-stage/60">
              <span className="flex items-center gap-2 text-soft tabular-nums">
                <Spinner label={load.label} />
                {load.progress === null ? null : `${Math.round(load.progress * 100)}%`}
              </span>
            </div>
          ) : null}
          {failure ? (
            <div className="absolute inset-0 bg-stage">
              <Notice title="The scene didn’t load" detail={failure} />
            </div>
          ) : null}
        </div>
        {isPhone ? (
          <footer className="flex shrink-0 flex-col gap-2 border-t border-line px-5 pt-2 pb-3">
            <div className="flex items-center justify-between">
              {cameras}
              <span className="flex">{cameraButtons}</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Button aria-pressed={vision.live} onClick={() => vision.setLive(!vision.live)}>
                <Scan aria-hidden className="size-[18px]" />
                {vision.live ? "Stop" : "Detect"}
              </Button>
              {renderButton}
            </div>
          </footer>
        ) : (
          <footer className="flex h-13 shrink-0 items-center gap-2 border-t border-line px-4">
            <Button disabled={blocked || vision.live || vision.busy} onClick={vision.detect}>
              <Scan aria-hidden className="size-4" />
              Detect
            </Button>
            {cameraButtons}
            <span className="ml-2 w-16 touch:w-24">
              <SwitchField label="Live" checked={vision.live} onChange={vision.setLive} />
            </span>
            <span
              ref={telemetry}
              className="ml-auto truncate whitespace-pre text-dim tabular-nums max-lg:invisible"
            />
            {renderButton}
          </footer>
        )}
      </section>
      {isPhone ? (
        <Sheet low title="Options" open={optionsOpen} onOpenChange={setOptionsOpen}>
          <div className="flex flex-col">{panel}</div>
        </Sheet>
      ) : (
        <aside
          aria-label="Options"
          className="flex w-[328px] shrink-0 flex-col overflow-y-auto border-l border-line max-lg:w-[272px]"
        >
          {panel}
        </aside>
      )}
      <PathTraceDialog trace={trace} />
    </div>
  );
}

const loadStudio = async () => {
  const [gallery, catalog] = await Promise.all([getPhotorealCatalog(), getStudio3DCatalog()]);
  return { gallery, catalog };
};

export function StudioView() {
  const { state, reload } = useResource(loadStudio);
  return (
    <Loaded state={state} label="Studio" onRetry={() => void reload()}>
      {({ gallery, catalog }) => <Studio catalog={catalog} gallery={gallery} />}
    </Loaded>
  );
}

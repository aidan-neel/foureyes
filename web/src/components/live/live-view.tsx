import {
  CameraRotate,
  SlidersHorizontal,
  SquareSplitHorizontal,
  Stop,
} from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getLiveDefenseStatus, getPhotorealCatalog } from "../../api/client";
import { useAwake } from "../../hooks/use-awake";
import { useResource } from "../../hooks/use-resource";
import { useIsPhone } from "../../lib/use-media";
import { PatchPicker } from "../patches/patch-picker";
import { Button, IconButton } from "../ui/button";
import { Segmented } from "../ui/segmented";
import { Sheet } from "../ui/sheet";
import { Notice } from "../ui/status";
import { reportFailure } from "../ui/toaster";
import { DetectionsList } from "./detections-list";
import { DetectorOptions } from "./detector-options";
import type { LivePatch, Target } from "./geometry";
import { fromFile, fromGallery } from "./live-patch";
import { LiveSpeed, LiveStatus } from "./live-status";
import {
  DEFAULT_OPTIONS,
  frameParams,
  type Layer,
  type LiveOptions,
  resolveOptions,
} from "./options";
import { PATCH_SCALE, PatchPanel, PatchSizeBar } from "./patch-panel";
import { PhoneControls } from "./phone-controls";
import { ScoreGraph } from "./score-graph";
import { Stage } from "./stage";
import { StartPanel } from "./start-panel";
import { useLiveSession } from "./use-live-session";
import { XRayShares } from "./xray-shares";

const LAYER_OPTIONS = [
  { value: "camera", label: "Camera" },
  { value: "defended", label: "Defended" },
  { value: "heatmap", label: "Heatmap" },
  { value: "xray", label: "X-ray" },
] as const;

export function LiveView({ active }: { readonly active: boolean }) {
  const { state: statusState } = useResource(getLiveDefenseStatus);
  const { state: catalogState } = useResource(getPhotorealCatalog);
  const status = statusState.status === "ready" ? statusState.data : null;
  const patches = catalogState.status === "ready" ? catalogState.data.patches : [];
  const isPhone = useIsPhone();

  const [options, setOptions] = useState<LiveOptions>(DEFAULT_OPTIONS);
  const [layer, setLayer] = useState<Layer>("camera");
  const [compare, setCompare] = useState(false);
  const [picked, setPicked] = useState<LivePatch | null>(null);
  const [patchScale, setPatchScale] = useState<number>(PATCH_SCALE.start);
  const [sheet, setSheet] = useState<"options" | "patch" | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const resolved = resolveOptions(options, status);
  const params = useMemo(
    () => frameParams(options, resolveOptions(options, status), layer === "xray"),
    [options, status, layer],
  );
  const session = useLiveSession({ params, patchScale });
  const { source, stop, placement } = session;
  const running = source !== "none" || session.flipping;
  const firstPatch = patches[0];
  const patch = picked ?? (firstPatch ? fromGallery(firstPatch) : null);

  useAwake(source === "camera" || source === "stream");

  useEffect(() => {
    if (!active) stop();
  }, [active, stop]);

  if (status && !status.ready) {
    return <Notice title="Detector isn’t ready" detail={status.error ?? undefined} />;
  }

  const change = (next: Partial<LiveOptions>) => setOptions((current) => ({ ...current, ...next }));

  const place = (target: Target) => {
    if (patch) void session.placePatch(patch, target);
  };

  const pick = (next: LivePatch) => {
    setPicked(next);
    setSheet(null);
    if (placement) void session.placePatch(next, placement.target);
  };

  const uploadPatch = async (file: File) => {
    try {
      pick(await fromFile(file));
    } catch (cause) {
      reportFailure("Patch didn’t open", cause);
    }
  };

  const upload = (file: File) => {
    if (file.type === "image/jpeg" || file.type === "image/png") void session.openPhoto(file);
    else reportFailure("Use a JPEG or PNG");
  };

  const layers = (
    <Segmented label="Layer" options={LAYER_OPTIONS} value={layer} onChange={setLayer} />
  );
  const details = (
    <>
      {layer === "xray" && session.frame?.xray ? <XRayShares xray={session.frame.xray} /> : null}
      {session.frame ? <ScoreGraph frame={session.frame} history={session.history} /> : null}
      <DetectorOptions status={status} options={options} resolved={resolved} onChange={change} />
      {session.frame ? <DetectionsList session={session} /> : null}
    </>
  );

  return (
    <div className="flex h-full">
      <input
        ref={fileRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) upload(file);
        }}
      />
      <section
        aria-label="Live"
        className="flex min-w-0 flex-1 flex-col md:gap-3 md:p-4 short:gap-1.5 short:p-2"
      >
        <header className="flex h-8 shrink-0 md:touch:h-11 items-center justify-between gap-4 max-md:h-13 max-md:pr-2 max-md:pl-5">
          <LiveStatus session={session} />
          <div className="flex items-center gap-3">
            {isPhone ? <LiveSpeed session={session} /> : running ? layers : null}
            <IconButton
              icon={SlidersHorizontal}
              label="Options"
              className="md:hidden"
              onClick={() => setSheet("options")}
            />
          </div>
        </header>
        <Stage
          session={session}
          layer={layer}
          compare={compare}
          patchScale={patchScale}
          showBoxes={options.runYolo}
          onPlace={place}
          tools={
            !isPhone ? null : placement ? (
              <PatchSizeBar scale={patchScale} onScale={setPatchScale} />
            ) : session.frame && layer === "camera" && source !== "stream" ? (
              <p className="fade-in pointer-events-none absolute inset-x-0 bottom-4 mx-auto w-fit rounded-full bg-black/60 px-4 py-2.5 text-[15px] font-medium text-white">
                Tap a person
              </p>
            ) : null
          }
        >
          {running ? null : (
            <StartPanel session={session} onUpload={() => fileRef.current?.click()} />
          )}
        </Stage>
        {running && isPhone ? (
          <>
            <div className="view-in no-scrollbar flex shrink-0 justify-center overflow-x-auto px-2 py-2">
              {layers}
            </div>
            <PhoneControls
              session={session}
              patch={patch}
              onChoosePatch={() => setSheet("patch")}
            />
          </>
        ) : null}
        {running && !isPhone ? (
          <footer className="view-in flex h-8 shrink-0 touch:h-11 items-center gap-2">
            <Button onClick={stop}>
              <Stop weight="fill" aria-hidden className="size-3.5" />
              Stop
            </Button>
            {session.canFlip ? (
              <IconButton
                icon={CameraRotate}
                label="Next camera"
                side="top"
                onClick={() => void session.flipCamera()}
              />
            ) : null}
            {layer === "camera" ? null : (
              <Button
                variant="plain"
                aria-pressed={compare}
                onClick={() => setCompare(!compare)}
                className="fade-in aria-pressed:bg-active aria-pressed:text-ink"
              >
                <SquareSplitHorizontal aria-hidden className="size-4" />
                Compare
              </Button>
            )}
            <span className="ml-auto">
              <LiveSpeed session={session} />
            </span>
          </footer>
        ) : null}
      </section>
      {isPhone ? null : (
        <aside
          aria-label="Details"
          className="flex w-[304px] shrink-0 flex-col gap-6 overflow-y-auto p-4 shadow-[-0.5px_0_0_var(--line)] max-lg:w-[272px]"
        >
          <PatchPanel
            patches={patches}
            patch={patch}
            placement={placement}
            scale={patchScale}
            onScale={setPatchScale}
            onPick={(next) => pick(fromGallery(next))}
            onUpload={(file) => void uploadPatch(file)}
            onRemove={session.removePatch}
          />
          {details}
        </aside>
      )}
      <Sheet
        low
        title="Options"
        open={isPhone && sheet === "options"}
        onOpenChange={(open) => setSheet(open ? "options" : null)}
      >
        <div className="flex flex-col gap-6">{details}</div>
      </Sheet>
      <Sheet
        title="Patches"
        open={isPhone && sheet === "patch"}
        onOpenChange={(open) => setSheet(open ? "patch" : null)}
      >
        <PatchPicker
          patches={patches}
          selected={patch?.id ?? null}
          onPick={(next) => pick(fromGallery(next))}
          onUpload={(file) => void uploadPatch(file)}
        />
      </Sheet>
    </div>
  );
}

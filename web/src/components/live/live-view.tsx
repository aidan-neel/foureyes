import {
  CameraRotate,
  SlidersHorizontal,
  SquareSplitHorizontal,
  Stop,
} from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getLiveDefenseStatus, getPhotorealCatalog, photoUrl } from "../../api/client";
import { useAwake } from "../../hooks/use-awake";
import { useResource } from "../../hooks/use-resource";
import { useIsPhone } from "../../lib/use-media";
import { PatchPicker } from "../patches/patch-picker";
import { Button, IconButton } from "../ui/button";
import { Sheet } from "../ui/sheet";
import { Notice } from "../ui/status";
import { reportFailure } from "../ui/toaster";
import { DetectionsList } from "./detections-list";
import { DetectorOptions } from "./detector-options";
import type { LivePatch, Target } from "./geometry";
import { LayerTiles } from "./layer-tiles";
import { LatencyChart, ScoreChart } from "./live-charts";
import { fromFile, fromGallery } from "./live-patch";
import { LiveMetrics, LiveSpeed, LiveStatus } from "./live-status";
import {
  DEFAULT_OPTIONS,
  frameParams,
  type Layer,
  type LiveOptions,
  resolveOptions,
} from "./options";
import { PATCH_SCALE, PatchPanel, PatchSizeBar } from "./patch-panel";
import { PhoneControls } from "./phone-controls";
import { Stage } from "./stage";
import { StartPanel } from "./start-panel";
import { useLiveSession } from "./use-live-session";
import { XRayShares } from "./xray-shares";

export function LiveView({ active }: { readonly active: boolean }) {
  const { state: statusState } = useResource(getLiveDefenseStatus);
  const { state: catalogState } = useResource(getPhotorealCatalog);
  const status = statusState.status === "ready" ? statusState.data : null;
  const patches = catalogState.status === "ready" ? catalogState.data.patches : [];
  const samples = catalogState.status === "ready" ? catalogState.data.photos : [];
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

  const openSample = async (id: string) => {
    try {
      const response = await fetch(photoUrl(id));
      if (!response.ok) throw new Error(`Status ${response.status}`);
      void session.openPhoto(new File([await response.blob()], id));
    } catch (cause) {
      reportFailure("Photo didn’t open", cause);
    }
  };

  const details = (
    <>
      {session.frame ? <DetectionsList session={session} /> : null}
      {layer === "xray" && session.frame?.xray ? <XRayShares xray={session.frame.xray} /> : null}
      <DetectorOptions status={status} options={options} resolved={resolved} onChange={change} />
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
      <section aria-label="Live" className="flex min-w-0 flex-1 flex-col">
        {running ? (
          <header className="flex h-11 shrink-0 items-center justify-between gap-4 border-b border-line px-4 touch:h-12 max-md:h-13 max-md:pr-2">
            <LiveStatus session={session} />
            {isPhone ? (
              <div className="flex items-center gap-2">
                <LiveSpeed session={session} />
                <IconButton
                  icon={SlidersHorizontal}
                  label="Options"
                  onClick={() => setSheet("options")}
                />
              </div>
            ) : (
              <div className="flex items-center gap-2">
                <LiveMetrics session={session} />
                <span className="mx-2 h-5 w-px bg-line" />
                {layer === "camera" ? null : (
                  <IconButton
                    icon={SquareSplitHorizontal}
                    label="Compare"
                    aria-pressed={compare}
                    onClick={() => setCompare(!compare)}
                  />
                )}
                {session.canFlip ? (
                  <IconButton
                    icon={CameraRotate}
                    label="Next camera"
                    onClick={() => void session.flipCamera()}
                  />
                ) : null}
                <Button onClick={stop}>
                  <Stop weight="fill" aria-hidden className="size-3.5" />
                  Stop
                </Button>
              </div>
            )}
          </header>
        ) : null}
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
              <p className="fade-in pointer-events-none absolute inset-x-0 bottom-3 mx-auto w-fit rounded-md bg-black/75 px-3 py-2 text-[15px] font-medium text-white">
                Tap a person
              </p>
            ) : null
          }
        >
          {running ? null : (
            <StartPanel
              session={session}
              samples={samples}
              onUpload={() => fileRef.current?.click()}
              onSample={(id) => void openSample(id)}
            />
          )}
        </Stage>
        {running && isPhone ? (
          <>
            <LayerTiles
              session={session}
              layer={layer}
              onChange={setLayer}
              className="h-22 shrink-0 grid-cols-4 p-2"
            />
            <PhoneControls
              session={session}
              patch={patch}
              onChoosePatch={() => setSheet("patch")}
            />
          </>
        ) : null}
        {running && !isPhone ? (
          <div className="flex h-54 shrink-0 gap-5 border-t border-line p-3 pr-4 short:h-24 short:p-2">
            <LayerTiles
              session={session}
              layer={layer}
              onChange={setLayer}
              className="w-76 shrink-0 grid-cols-2 grid-rows-2 short:grid-cols-4 short:grid-rows-1"
            />
            <ScoreChart session={session} />
            <div className="flex min-w-0 flex-1 max-xl:hidden">
              <LatencyChart session={session} />
            </div>
          </div>
        ) : null}
      </section>
      {isPhone ? null : (
        <aside
          aria-label="Details"
          className="flex w-[328px] shrink-0 flex-col overflow-y-auto border-l border-line max-lg:w-[280px]"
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
        <div className="flex flex-col">
          {session.frame ? (
            <div className="flex h-36 pt-1 pb-3">
              <ScoreChart session={session} />
            </div>
          ) : null}
          {details}
        </div>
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

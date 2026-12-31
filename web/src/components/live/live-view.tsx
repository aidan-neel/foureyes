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
import { cx } from "../../lib/cx";
import { useIsPhone } from "../../lib/use-media";
import { PatchPicker } from "../patches/patch-picker";
import { Button, IconButton } from "../ui/button";
import { Segmented } from "../ui/segmented";
import { Sheet } from "../ui/sheet";
import { SidePanel } from "../ui/side-panel";
import { Notice } from "../ui/status";
import { reportFailure } from "../ui/toaster";
import { TopBar } from "../ui/top-bar";
import { DetectionsList } from "./detections-list";
import { DetectorOptions } from "./detector-options";
import type { LivePatch, Target } from "./geometry";
import { LayerCards } from "./layer-cards";
import { LatencyChart, ScoreChart } from "./live-charts";
import { fromFile, fromGallery } from "./live-patch";
import { LiveMetrics, LiveStatus } from "./live-status";
import {
  DEFAULT_OPTIONS,
  frameParams,
  LAYERS,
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

const SOURCES = { none: "", camera: "Camera", photo: "Photo", stream: "Stream" } as const;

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

  const detector = { status, options, resolved, onChange: change };
  const details = (
    <>
      {session.frame ? <DetectionsList session={session} /> : null}
      {layer === "xray" && session.frame?.xray ? <XRayShares xray={session.frame.xray} /> : null}
      <DetectorOptions {...detector} />
    </>
  );
  const fileInput = (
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
  );

  return (
    <div className="flex h-full">
      {fileInput}
      <section aria-label="Live" className="flex min-w-0 flex-1 flex-col">
        {running ? (
          <TopBar
            title={<LiveStatus session={session} />}
            detail={
              <>
                <span className="short:hidden">{SOURCES[source]}</span>
                <span className="hidden short:inline">
                  <LiveMetrics session={session} />
                </span>
              </>
            }
          >
            {isPhone ? (
              <>
                <span className="text-dim tabular-nums">
                  <LiveMetrics session={session} />
                </span>
                <IconButton
                  icon={SlidersHorizontal}
                  look="cap"
                  label="Options"
                  className="ml-1.5 rounded-full!"
                  onClick={() => setSheet("options")}
                />
              </>
            ) : (
              <>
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
                  <Stop weight="fill" aria-hidden className="size-3" />
                  Stop
                </Button>
              </>
            )}
          </TopBar>
        ) : null}
        <div
          className={cx(
            "flex min-h-0 flex-1 flex-col",
            running && "md:gap-2 md:px-4 md:pb-4 short:gap-1 short:px-2 short:pb-1",
          )}
        >
          {running && !isPhone ? (
            <LayerCards session={session} layer={layer} onChange={setLayer} />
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
                <p className="fade-in pointer-events-none absolute inset-x-0 bottom-3 mx-auto w-fit rounded-full bg-black/75 px-4 py-2 text-[15px] text-white">
                  Tap a person
                </p>
              ) : null
            }
          >
            {running ? null : (
              <div className="absolute inset-0">
                <StartPanel
                  session={session}
                  detector={detector}
                  samples={samples}
                  onUpload={() => fileRef.current?.click()}
                  onSample={(id) => void openSample(id)}
                />
              </div>
            )}
          </Stage>
          {running ? (
            <Segmented
              label="Layer"
              options={LAYERS}
              value={layer}
              onChange={setLayer}
              className="no-scrollbar shrink-0 justify-center overflow-x-auto max-md:px-3 max-md:py-2 md:hidden short:flex"
            />
          ) : null}
          {running && isPhone ? (
            <PhoneControls
              session={session}
              patch={patch}
              onChoosePatch={() => setSheet("patch")}
            />
          ) : null}
          {running && !isPhone ? (
            <div className="grid h-40 shrink-0 grid-cols-2 gap-2 short:hidden">
              <ScoreChart session={session} />
              <LatencyChart session={session} />
            </div>
          ) : null}
        </div>
      </section>
      {running && !isPhone ? (
        <SidePanel label="Details">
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
        </SidePanel>
      ) : null}
      <Sheet
        low
        title="Options"
        open={isPhone && sheet === "options"}
        onOpenChange={(open) => setSheet(open ? "options" : null)}
      >
        <div className="flex flex-col gap-4">
          {session.frame ? (
            <div className="flex h-40">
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

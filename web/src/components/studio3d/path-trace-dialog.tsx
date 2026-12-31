import { DownloadSimple, X } from "@phosphor-icons/react";
import {
  Dialog,
  DialogBackdrop,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@ui-sdk/react/dialog";
import { useEffect, useState } from "react";
import type { StudioPathTraceResponse } from "../../api/studio3d-schema";
import { formatMs, formatSigned, modelLabel } from "../../lib/format";
import { Button, buttonClass } from "../ui/button";
import { Row, Section, SelectField, SwitchField } from "../ui/fields";
import { Split } from "../ui/split";
import { DataTable } from "../ui/table";
import { type Capture, type PathTrace, SAMPLES } from "./use-path-trace";
import { ModelBoxes } from "./vision-overlay";

const LAYERS = [
  { value: "original", label: "Original" },
  { value: "heatmap", label: "Heatmap" },
  { value: "defended", label: "Defended" },
] as const;
type Layer = (typeof LAYERS)[number]["value"];

const AGAINST = [
  { value: "gray", label: "Gray poster" },
  { value: "preview", label: "Preview" },
] as const;
type Against = (typeof AGAINST)[number]["value"];

const fill = "absolute inset-0 size-full object-cover";

function usePreviewUrl(preview: Blob) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const next = URL.createObjectURL(preview);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [preview]);
  return url;
}

const confidence = (value: number | undefined) =>
  value === undefined ? "–" : `${Math.round(value * 100)}%`;

interface ScoresProps {
  readonly result: StudioPathTraceResponse;
  readonly shown: string;
  readonly onShow: (model: string) => void;
}

function Scores({ result, shown, onShow }: ScoresProps) {
  return (
    <DataTable
      label="Person seen on the poster"
      head={["Model", "Patch", "Gray"]}
      rows={result.models.map(({ model, on_poster_conf }) => ({
        key: model,
        selected: model === shown,
        onSelect: () => onShow(model),
        cells: [
          modelLabel(model),
          confidence(on_poster_conf),
          confidence(result.gray_models.find((item) => item.model === model)?.on_poster_conf),
        ],
      }))}
    />
  );
}

function Contents({ capture, trace }: { readonly capture: Capture; readonly trace: PathTrace }) {
  const { result } = capture;
  const { foureyes, gray_control_data_url: gray } = result;
  const [layer, setLayer] = useState<Layer>("original");
  const [against, setAgainst] = useState<Against>(gray ? "gray" : "preview");
  const [boxes, setBoxes] = useState(true);
  const [shown, setShown] = useState(result.models[0]?.model ?? "");
  const preview = usePreviewUrl(capture.preview);
  const showGray = against === "gray" && gray;
  const defended = layer === "defended" ? foureyes?.mitigated_data_url : null;
  const heatmap = layer === "heatmap" ? foureyes?.heatmap_data_url : null;
  const seenBy = (list: StudioPathTraceResponse["models"]) =>
    boxes ? list.find((item) => item.model === shown)?.detections : undefined;
  const layers = LAYERS.filter(
    ({ value }) =>
      value === "original" ||
      (value === "heatmap" ? foureyes?.heatmap_data_url : foureyes?.mitigated_data_url),
  );
  const rightSource = showGray ? gray : preview;

  return (
    <div className="flex min-h-0 flex-1 gap-6 max-md:flex-col max-md:gap-5 max-md:overflow-y-auto">
      <div className="@container min-w-0 flex-1 max-md:flex-none">
        <div
          className="relative aspect-(--ratio) mx-auto w-[min(100cqw,calc((100dvh-128px)*var(--ratio)))] max-md:w-[min(100cqw,calc(52dvh*var(--ratio)))] overflow-hidden rounded-lg bg-stage"
          style={{ "--ratio": result.width / result.height } as React.CSSProperties}
        >
          <Split
            leftName="path trace"
            left={
              <>
                <img src={defended ?? result.image_data_url} alt="Path trace" className={fill} />
                {heatmap ? (
                  <img src={heatmap} alt="" className={`${fill} opacity-70 mix-blend-screen`} />
                ) : null}
                <ModelBoxes
                  size={result}
                  detections={
                    defended && boxes ? foureyes?.after_detections : seenBy(result.models)
                  }
                />
              </>
            }
            right={
              rightSource ? (
                <>
                  <img
                    src={rightSource}
                    alt={showGray ? "Gray poster" : "Preview"}
                    className={fill}
                  />
                  {showGray ? (
                    <ModelBoxes size={result} detections={seenBy(result.gray_models)} />
                  ) : null}
                </>
              ) : null
            }
          />
        </div>
      </div>
      <div className="-mx-4 flex max-h-[calc(100dvh-128px)] w-76 shrink-0 flex-col overflow-y-auto max-md:mx-0 max-md:max-h-none max-md:w-auto max-md:overflow-visible">
        <Section title="Compare">
          <SelectField label="Left" options={layers} value={layer} onChange={setLayer} />
          <SelectField
            label="Right"
            options={AGAINST.filter(({ value }) => value !== "gray" || gray)}
            value={against}
            onChange={setAgainst}
          />
          <SwitchField label="Boxes" checked={boxes} onChange={setBoxes} />
        </Section>
        <Section title="Person on poster">
          <Scores result={result} shown={shown} onShow={setShown} />
          {foureyes ? (
            <Row label={foureyes.flagged ? "Patch found" : "No patch"}>
              {formatSigned(foureyes.score, 1)}
            </Row>
          ) : null}
        </Section>
        <div className="mt-auto flex flex-col gap-2 px-4 pt-4 max-md:px-0">
          <SelectField
            label="Samples"
            options={SAMPLES.map(({ value }) => ({ value, label: value }))}
            value={trace.samples}
            onChange={trace.setSamples}
          />
          <Button onClick={trace.again} disabled={trace.busy}>
            {trace.busy ? `Rendering ${trace.seconds} s` : "Render again"}
          </Button>
          <a
            href={result.image_data_url}
            download={`path-trace-${result.spp}.png`}
            className={buttonClass("key")}
          >
            <DownloadSimple aria-hidden className="size-4" />
            Download
          </a>
        </div>
      </div>
    </div>
  );
}

export function PathTraceDialog({ trace }: { readonly trace: PathTrace }) {
  const { capture } = trace;
  return (
    <Dialog open={capture !== null} onOpenChange={(open) => !open && trace.close()}>
      <DialogBackdrop />
      <DialogContent
        initialFocus="content"
        className="fixed inset-6 m-auto flex h-fit max-h-none w-auto max-w-[1320px] flex-col gap-4 rounded-xl bg-canvas p-4 text-ink outline-none max-md:inset-0 max-md:m-0 max-md:h-dvh max-md:max-w-none max-md:rounded-none max-md:px-5 max-md:pt-[calc(8px+env(safe-area-inset-top))] max-md:pb-[calc(16px+env(safe-area-inset-bottom))]"
      >
        <div className="flex shrink-0 items-center gap-3">
          <DialogTitle className="text-title font-semibold max-md:text-[17px]">
            Path trace
          </DialogTitle>
          <DialogDescription className="text-dim tabular-nums">
            {capture ? formatMs(capture.result.render_ms) : ""}
          </DialogDescription>
          <DialogClose
            aria-label="Close"
            className="ml-auto grid size-8 place-items-center rounded-lg text-dim transition-colors duration-100 hover:bg-field hover:text-ink max-md:-mr-3 touch:size-11"
          >
            <X weight="bold" aria-hidden className="size-3.5 touch:size-[18px]" />
          </DialogClose>
        </div>
        {capture ? <Contents capture={capture} trace={trace} /> : null}
      </DialogContent>
    </Dialog>
  );
}

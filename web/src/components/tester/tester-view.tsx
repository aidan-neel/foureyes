import { Play } from "@mynaui/icons-react";
import { Button, cn, EmptyState, Skeleton, StatusNotice } from "@neel-ui/react";
import { useState } from "react";
import { renderTest } from "../../api/client";
import type { Catalog, GallerySplit, Objective, RenderResponse } from "../../api/photoreal-schema";
import { errorMessage } from "../../hooks/use-resource";
import { PatchPanel } from "./patch-panel";
import { PhotoPicker } from "./photo-picker";
import { PrintSizeControl } from "./print-size-control";
import { ResultView } from "./result-view";
import {
  defaultSideCm,
  initialSelection,
  objectiveOf,
  type PatchChoice,
  type PhotoChoice,
  reconcile,
  renderRequest,
  type Selection,
  selectedPatch,
  sizeAppliesTo,
  type UploadedImage,
  type UploadedPatch,
} from "./selection";

type RenderState =
  | { readonly status: "idle" }
  | { readonly status: "pending"; readonly last: RenderResponse | null }
  | { readonly status: "error"; readonly message: string; readonly last: RenderResponse | null }
  | { readonly status: "ready"; readonly result: RenderResponse };

const lastResult = (state: RenderState) => {
  if (state.status === "ready") return state.result;
  if (state.status === "idle") return null;

  return state.last;
};

function ResultSkeleton() {
  return (
    <div aria-hidden="true" className="flex flex-col gap-5">
      <Skeleton className="h-7 w-2/3 rounded-md" />
      <div className="grid gap-4 sm:grid-cols-2">
        <Skeleton className="aspect-[3/4] w-full rounded-card" />
        <Skeleton className="aspect-[3/4] w-full rounded-card" />
      </div>
      <Skeleton className="h-28 w-full rounded-card" />
    </div>
  );
}

interface ResultPaneProps {
  readonly state: RenderState;
  readonly heldOut: string;
  readonly onRetry: () => void;
}

function ResultPane({ state, heldOut, onRetry }: ResultPaneProps) {
  const last = lastResult(state);
  const pending = state.status === "pending";

  return (
    <section aria-label="Result" aria-busy={pending} className="flex min-w-0 flex-col gap-4">
      {state.status === "error" ? (
        <StatusNotice
          tone="danger"
          title="Render failed"
          description={state.message}
          action={<Button onClick={onRetry}>Retry</Button>}
        />
      ) : null}
      {state.status === "idle" ? (
        <EmptyState
          title="No render yet"
          description="Pick a patch and a photo, then press Render. The server composites the patch and runs YOLO11n, YOLOv8n and the held-out YOLO11m on both images."
        />
      ) : null}
      {pending && !last ? <ResultSkeleton /> : null}
      {last ? (
        <div
          className={cn(
            "transition-opacity motion-reduce:transition-none",
            pending && "opacity-50",
          )}
        >
          <ResultView result={last} heldOut={heldOut} />
        </div>
      ) : null}
    </section>
  );
}

export function TesterView({ catalog }: { readonly catalog: Catalog }) {
  const [selection, setSelection] = useState<Selection>(() => initialSelection(catalog));
  const [render, setRender] = useState<RenderState>({ status: "idle" });
  const objective = objectiveOf(catalog, selection);
  const request = renderRequest(catalog, selection);
  const pending = render.status === "pending";

  const update = (next: Selection) => setSelection(reconcile(catalog, next));

  const choosePatch = (patch: PatchChoice) => update({ ...selection, patch });

  const uploadPatch = (uploaded: UploadedPatch) => {
    if (selection.uploadedPatch) URL.revokeObjectURL(selection.uploadedPatch.previewUrl);
    update({ ...selection, uploadedPatch: uploaded, patch: { source: "upload" } });
  };

  const changeObjective = (next: Objective) => {
    if (!selection.uploadedPatch) return;
    update({ ...selection, uploadedPatch: { ...selection.uploadedPatch, objective: next } });
  };

  const choosePhoto = (photo: PhotoChoice) => update({ ...selection, photo });

  const uploadPhoto = (uploaded: UploadedImage) => {
    if (selection.uploadedPhoto) URL.revokeObjectURL(selection.uploadedPhoto.previewUrl);
    update({ ...selection, uploadedPhoto: uploaded, photo: { source: "upload" } });
  };

  const changeSplit = (split: GallerySplit) => setSelection({ ...selection, split });

  const changePrintedSize = (printedSizeIn: number | null | undefined) =>
    update({ ...selection, printedSizeIn });

  const run = async () => {
    if (!request || pending) return;

    const last = lastResult(render);
    setRender({ status: "pending", last });

    try {
      setRender({ status: "ready", result: await renderTest(request) });
    } catch (cause) {
      setRender({ status: "error", message: errorMessage(cause), last });
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(320px,360px)_minmax(0,1fr)] lg:gap-8">
      <aside
        aria-label="Test setup"
        className="flex min-w-0 flex-col gap-5 lg:sticky lg:top-20 lg:self-start"
      >
        <PatchPanel
          patches={catalog.patches}
          heldOut={catalog.held_out_model}
          choice={selection.patch}
          uploaded={selection.uploadedPatch}
          onChoose={choosePatch}
          onUploaded={uploadPatch}
          onObjectiveChange={changeObjective}
        />
        <PhotoPicker
          catalog={catalog}
          objective={objective}
          split={selection.split}
          choice={selection.photo}
          uploaded={selection.uploadedPhoto}
          onSplitChange={changeSplit}
          onChoose={choosePhoto}
          onUploaded={uploadPhoto}
        />
        <PrintSizeControl
          patch={selectedPatch(catalog, selection)}
          applies={sizeAppliesTo(catalog, selection)}
          defaultSideCm={defaultSideCm(catalog, selection)}
          printedSizeIn={selection.printedSizeIn}
          onChange={changePrintedSize}
        />
        <Button
          variant="primary"
          disabled={!request}
          status={pending ? "pending" : "idle"}
          pendingLabel="Rendering…"
          onClick={() => void run()}
        >
          <Play />
          Render
        </Button>
      </aside>
      <ResultPane state={render} heldOut={catalog.held_out_model} onRetry={() => void run()} />
    </div>
  );
}

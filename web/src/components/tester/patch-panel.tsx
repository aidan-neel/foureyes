import type { GalleryPatch, Objective } from "../../api/photoreal-schema";
import { SelectedPatch, UploadedPatchCard } from "./patch-detail";
import { PatchGallery } from "./patch-gallery";
import type { PatchChoice, UploadedPatch } from "./selection";
import { UploadButton } from "./upload-button";

interface PatchPanelProps {
  readonly patches: readonly GalleryPatch[];
  readonly heldOut: string;
  readonly choice: PatchChoice | null;
  readonly uploaded: UploadedPatch | null;
  readonly onChoose: (choice: PatchChoice) => void;
  readonly onUploaded: (patch: UploadedPatch) => void;
  readonly onObjectiveChange: (objective: Objective) => void;
}

export function PatchPanel({
  patches,
  heldOut,
  choice,
  uploaded,
  onChoose,
  onUploaded,
  onObjectiveChange,
}: PatchPanelProps) {
  const selectedId = choice?.source === "gallery" ? choice.id : null;
  const selected = patches.find((patch) => patch.id === selectedId);

  return (
    <section aria-labelledby="patch-heading" className="flex flex-col gap-2">
      <div className="flex min-h-8 items-center justify-between gap-2">
        <h2 id="patch-heading" className="text-fg-muted text-label">
          Patch
        </h2>
        <UploadButton
          kind="patch"
          label="Upload patch"
          onUploaded={(image) => onUploaded({ ...image, objective: uploaded?.objective ?? "fni" })}
        />
      </div>
      {uploaded ? (
        <UploadedPatchCard
          patch={uploaded}
          selected={choice?.source === "upload"}
          onSelect={() => onChoose({ source: "upload" })}
          onObjectiveChange={onObjectiveChange}
        />
      ) : null}
      {selected ? <SelectedPatch patch={selected} heldOut={heldOut} /> : null}
      {patches.length > 0 ? (
        <PatchGallery
          patches={patches}
          selectedId={selectedId}
          onChoose={(id) => onChoose({ source: "gallery", id })}
        />
      ) : (
        <p className="text-fg-muted text-meta">
          No patches found under runs/ or datasets/patch_forge_v1/. Upload a square PNG or JPEG.
        </p>
      )}
    </section>
  );
}

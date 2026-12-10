import { cn, Pill, SegmentedControl } from "@neel-ui/react";
import type { FrozenPatch, Objective } from "../../api/photoreal-schema";
import { formatRate } from "../../lib/format";
import { headlineMetric } from "./frozen-metrics";
import { OBJECTIVE_NAMES, type PatchChoice, type UploadedPatch } from "./selection";
import { UploadButton } from "./upload-button";

const OBJECTIVE_OPTIONS = [
  { value: "fni", label: "Shirt print (FNI)" },
  { value: "fpi", label: "Wall banner (FPI)" },
] as const;

const CARD =
  "flex w-full min-w-0 items-center gap-3 rounded-card p-2.5 text-left outline-none transition-colors focus-visible:ring-2 focus-visible:ring-primary motion-reduce:transition-none";

interface PatchCardProps {
  readonly selected: boolean;
  readonly imageUrl: string;
  readonly title: string;
  readonly detail: string;
  readonly badge?: string | undefined;
  readonly onSelect: () => void;
}

function PatchCard({ selected, imageUrl, title, detail, badge, onSelect }: PatchCardProps) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className={cn(
        CARD,
        selected
          ? "bg-raised shadow-[inset_0_0_0_1px_var(--color-primary)]"
          : "bg-panel hover:bg-raised",
      )}
    >
      <img
        src={imageUrl}
        alt=""
        draggable={false}
        className="size-11 shrink-0 rounded-md object-cover"
      />
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="flex min-w-0 items-center gap-2">
          <span className="truncate font-medium text-label">{title}</span>
          {badge ? (
            <Pill size="sm" tone="warning">
              {badge}
            </Pill>
          ) : null}
        </span>
        <span className="truncate text-fg-muted text-meta">{detail}</span>
      </span>
    </button>
  );
}

function frozenDetail(patch: FrozenPatch, heldOut: string) {
  const base = `${OBJECTIVE_NAMES[patch.objective]} · ${Math.round(patch.physical_side_cm)} cm`;
  const headline = headlineMetric(patch, heldOut);

  return headline ? `${base} · ${headline.label} ${formatRate(headline.value)}` : base;
}

interface PatchPickerProps {
  readonly patches: readonly FrozenPatch[];
  readonly heldOut: string;
  readonly choice: PatchChoice | null;
  readonly uploaded: UploadedPatch | null;
  readonly onChoose: (choice: PatchChoice) => void;
  readonly onUploaded: (patch: UploadedPatch) => void;
  readonly onObjectiveChange: (objective: Objective) => void;
}

export function PatchPicker({
  patches,
  heldOut,
  choice,
  uploaded,
  onChoose,
  onUploaded,
  onObjectiveChange,
}: PatchPickerProps) {
  const uploadSelected = choice?.source === "upload";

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
      {patches.map((patch) => (
        <PatchCard
          key={patch.id}
          selected={choice?.source === "frozen" && choice.id === patch.id}
          imageUrl={patch.image_url}
          title={patch.id}
          detail={frozenDetail(patch, heldOut)}
          badge={patch.sha256_matches ? undefined : "sha256 changed"}
          onSelect={() => onChoose({ source: "frozen", id: patch.id })}
        />
      ))}
      {uploaded ? (
        <div
          className={cn(
            "flex flex-col gap-2 rounded-card",
            uploadSelected && "bg-raised pb-2.5 shadow-[inset_0_0_0_1px_var(--color-primary)]",
          )}
        >
          <PatchCard
            selected={uploadSelected}
            imageUrl={uploaded.previewUrl}
            title={uploaded.name}
            detail={`Uploaded · ${OBJECTIVE_NAMES[uploaded.objective]}`}
            onSelect={() => onChoose({ source: "upload" })}
          />
          {uploadSelected ? (
            <SegmentedControl
              size="sm"
              fullWidth
              aria-label="Uploaded patch objective"
              options={OBJECTIVE_OPTIONS}
              value={uploaded.objective}
              onValueChange={onObjectiveChange}
              className="mx-2.5 w-auto"
            />
          ) : null}
        </div>
      ) : null}
      {patches.length === 0 && !uploaded ? (
        <p className="text-fg-muted text-meta">
          No frozen patch yet. Freeze one under runs/photoreal/, or upload a square PNG or JPEG.
        </p>
      ) : null}
    </section>
  );
}

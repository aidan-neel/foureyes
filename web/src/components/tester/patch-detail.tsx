import type { NeelTone } from "@neel-ui/react";
import { cn, Pill, SegmentedControl } from "@neel-ui/react";
import type { ReactNode } from "react";
import type { GalleryPatch, Objective, PatchBadge } from "../../api/photoreal-schema";
import { formatRate, humanize, modelLabel, physicalLabel } from "../../lib/format";
import { headlineMetric } from "./patch-metrics";
import { OBJECTIVE_NAMES, type UploadedPatch } from "./selection";

export const BADGES: Record<PatchBadge, { readonly label: string; readonly tone: NeelTone }> = {
  frozen: { label: "Frozen", tone: "success" },
  earlier_iteration: { label: "Earlier iteration", tone: "neutral" },
  fresh: { label: "Fresh attack", tone: "info" },
  earlier: { label: "Earlier", tone: "neutral" },
};

const OBJECTIVE_OPTIONS = [
  { value: "fni", label: "Handheld poster (FNI)" },
  { value: "fpi", label: "Wall poster (FPI)" },
] as const;

const objectiveName = (patch: GalleryPatch) =>
  patch.objective === "misclassify"
    ? "Misclassify, shown on the shirt"
    : OBJECTIVE_NAMES[patch.render_objective];

function Fact({ term, children }: { readonly term: string; readonly children: ReactNode }) {
  return (
    <div className="flex min-w-0 gap-2">
      <dt className="w-16 shrink-0 text-fg-muted">{term}</dt>
      <dd className="min-w-0 truncate">{children}</dd>
    </div>
  );
}

function Score({ patch, heldOut }: { readonly patch: GalleryPatch; readonly heldOut: string }) {
  const headline = headlineMetric(patch, heldOut);
  if (headline) {
    return (
      <p className="text-label">
        <span className="font-mono tabular-nums">{formatRate(headline.value)}</span>{" "}
        <span className="text-fg-muted">
          {headline.label} on {modelLabel(heldOut)} (held out)
        </span>
      </p>
    );
  }

  const score = patch.trained_score;
  if (score) {
    return (
      <p className="text-label">
        <span className="font-mono tabular-nums">{formatRate(score.value)}</span>{" "}
        <span className="text-fg-muted">{score.label}, from its own trainer</span>
      </p>
    );
  }

  return (
    <p className="text-fg-muted text-meta">
      {patch.metrics_note ?? "No benchmark on this compositor yet."}
    </p>
  );
}

interface SelectedPatchProps {
  readonly patch: GalleryPatch;
  readonly heldOut: string;
}

export function SelectedPatch({ patch, heldOut }: SelectedPatchProps) {
  const badge = BADGES[patch.badge];

  return (
    <div className="flex flex-col gap-2.5 rounded-card bg-panel p-3">
      <div className="flex min-w-0 items-start gap-3">
        <img
          src={patch.thumb_url}
          alt=""
          draggable={false}
          className="size-16 shrink-0 rounded-md bg-chrome object-cover"
        />
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <p className="truncate font-medium text-body" title={patch.name}>
            {patch.name}
          </p>
          <div className="flex flex-wrap gap-1">
            <Pill size="sm" tone={badge.tone}>
              {badge.label}
            </Pill>
            {patch.frozen && !patch.frozen.sha256_matches ? (
              <Pill size="sm" tone="warning">
                sha256 changed
              </Pill>
            ) : null}
          </div>
          <Score patch={patch} heldOut={heldOut} />
        </div>
      </div>
      <dl className="flex flex-col gap-0.5 text-meta">
        <Fact term="Objective">{objectiveName(patch)}</Fact>
        <Fact term="Target">{humanize(patch.target_class)}</Fact>
        <Fact term="Print">{physicalLabel(patch)}</Fact>
        {patch.split ? <Fact term="Split">{patch.split}</Fact> : null}
        <Fact term="Source">
          <span className="font-mono" title={patch.source}>
            {patch.source}
          </span>
        </Fact>
      </dl>
      {patch.caveats.length > 0 ? (
        <ul aria-label="Caveats" className="flex flex-col gap-1 text-meta text-warning">
          {patch.caveats.map((caveat) => (
            <li key={caveat}>{caveat}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

interface UploadedPatchCardProps {
  readonly patch: UploadedPatch;
  readonly selected: boolean;
  readonly onSelect: () => void;
  readonly onObjectiveChange: (objective: Objective) => void;
}

export function UploadedPatchCard({
  patch,
  selected,
  onSelect,
  onObjectiveChange,
}: UploadedPatchCardProps) {
  return (
    <div
      className={cn(
        "flex flex-col gap-2 rounded-card bg-panel",
        selected && "bg-raised pb-2.5 shadow-[inset_0_0_0_1px_var(--color-primary)]",
      )}
    >
      <button
        type="button"
        aria-pressed={selected}
        onClick={onSelect}
        className="flex w-full min-w-0 items-center gap-3 rounded-card p-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-primary"
      >
        <img
          src={patch.previewUrl}
          alt=""
          draggable={false}
          className="size-11 shrink-0 rounded-md object-cover"
        />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate font-medium text-label">{patch.name}</span>
          <span className="truncate text-fg-muted text-meta">
            Uploaded · 40 × 40 in · matte paper · {OBJECTIVE_NAMES[patch.objective]}
          </span>
        </span>
      </button>
      {selected ? (
        <SegmentedControl
          size="sm"
          fullWidth
          aria-label="Uploaded patch objective"
          options={OBJECTIVE_OPTIONS}
          value={patch.objective}
          onValueChange={onObjectiveChange}
          className="mx-2.5 w-auto"
        />
      ) : null}
    </div>
  );
}

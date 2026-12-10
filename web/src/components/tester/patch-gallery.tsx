import { Search } from "@mynaui/icons-react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  cn,
  Input,
  SegmentedControl,
} from "@neel-ui/react";
import { useState } from "react";
import type { GalleryGroup, GalleryPatch } from "../../api/photoreal-schema";
import { humanize } from "../../lib/format";
import {
  filterPatches,
  type GalleryFilter,
  GROUP_TITLES,
  type GroupFilter,
  groupPatches,
  type ObjectiveFilter,
} from "./gallery-filter";
import { BADGES } from "./patch-detail";

const OBJECTIVE_FILTERS: readonly { value: ObjectiveFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "fni", label: "Shirt (FNI)" },
  { value: "fpi", label: "Banner (FPI)" },
];

const GROUP_FILTERS: readonly { value: GroupFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "photoreal", label: "Photoreal" },
  { value: "fresh", label: "Fresh" },
  { value: "earlier", label: "Earlier" },
];

const GROUP_ORDER: readonly GalleryGroup[] = ["photoreal", "fresh", "earlier"];

const TILE =
  "relative aspect-square w-full overflow-hidden rounded-md bg-chrome outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-primary motion-reduce:transition-none";

interface TileProps {
  readonly patch: GalleryPatch;
  readonly selected: boolean;
  readonly onSelect: () => void;
}

function Tile({ patch, selected, onSelect }: TileProps) {
  const label = `${patch.name} · ${BADGES[patch.badge].label} · ${patch.render_objective.toUpperCase()} · ${humanize(patch.target_class)}`;

  return (
    <button
      type="button"
      aria-pressed={selected}
      aria-label={label}
      title={label}
      onClick={onSelect}
      className={cn(TILE, selected && "shadow-[0_0_0_2px_var(--color-primary)]")}
    >
      <img
        src={patch.thumb_url}
        alt=""
        loading="lazy"
        decoding="async"
        draggable={false}
        className={cn(
          "size-full object-cover transition-opacity motion-reduce:transition-none",
          selected ? "opacity-100" : "opacity-85 hover:opacity-100",
        )}
      />
      {patch.badge === "frozen" ? (
        <span
          aria-hidden="true"
          className="absolute top-1 right-1 size-2 rounded-full bg-success shadow-[0_0_0_1.5px_var(--color-chrome)]"
        />
      ) : null}
    </button>
  );
}

interface TileGridProps {
  readonly label: string;
  readonly patches: readonly GalleryPatch[];
  readonly selectedId: string | null;
  readonly onChoose: (id: string) => void;
}

function TileGrid({ label, patches, selectedId, onChoose }: TileGridProps) {
  return (
    <ul aria-label={label} className="grid grid-cols-5 gap-1.5 sm:grid-cols-8 lg:grid-cols-5">
      {patches.map((patch) => (
        <li key={patch.id}>
          <Tile
            patch={patch}
            selected={patch.id === selectedId}
            onSelect={() => onChoose(patch.id)}
          />
        </li>
      ))}
    </ul>
  );
}

interface GroupSectionProps extends Omit<TileGridProps, "label"> {
  readonly group: GalleryGroup;
  readonly collapsible: boolean;
  readonly forceOpen: boolean;
}

function GroupSection({
  group,
  collapsible,
  forceOpen,
  patches,
  selectedId,
  onChoose,
}: GroupSectionProps) {
  const title = GROUP_TITLES[group];
  const containsSelected = patches.some((patch) => patch.id === selectedId);
  const [open, setOpen] = useState(containsSelected);
  const grid = (
    <TileGrid label={title} patches={patches} selectedId={selectedId} onChoose={onChoose} />
  );

  if (!collapsible) {
    return (
      <section className="flex flex-col gap-1.5">
        <h3 className="text-fg-muted text-meta">
          {title} <span className="text-fg-faint">{patches.length}</span>
        </h3>
        {grid}
      </section>
    );
  }

  return (
    <Collapsible open={open || forceOpen} onOpenChange={setOpen}>
      <CollapsibleTrigger className="text-meta">
        {title} <span className="font-normal text-fg-faint">{patches.length}</span>
      </CollapsibleTrigger>
      <CollapsibleContent className="pt-1.5">{grid}</CollapsibleContent>
    </Collapsible>
  );
}

interface PatchGalleryProps {
  readonly patches: readonly GalleryPatch[];
  readonly selectedId: string | null;
  readonly onChoose: (id: string) => void;
}

export function PatchGallery({ patches, selectedId, onChoose }: PatchGalleryProps) {
  const [filter, setFilter] = useState<GalleryFilter>({
    objective: "all",
    group: "all",
    query: "",
  });
  const shown = filterPatches(patches, filter);
  const groups = groupPatches(shown);
  const clear = () => setFilter({ objective: "all", group: "all", query: "" });

  return (
    <div className="flex flex-col gap-2">
      <Input
        size="md"
        type="search"
        aria-label="Search patches by name or target class"
        placeholder="Search name or target, e.g. chair"
        leading={<Search aria-hidden="true" />}
        clearable
        value={filter.query}
        onChange={(event) => setFilter({ ...filter, query: event.target.value })}
      />
      <SegmentedControl
        size="sm"
        fullWidth
        aria-label="Render mode"
        options={OBJECTIVE_FILTERS}
        value={filter.objective}
        onValueChange={(objective) => setFilter({ ...filter, objective })}
      />
      <SegmentedControl
        size="sm"
        fullWidth
        aria-label="Patch source"
        options={GROUP_FILTERS}
        value={filter.group}
        onValueChange={(group) => setFilter({ ...filter, group })}
      />
      <p aria-live="polite" className="text-fg-faint text-meta">
        {shown.length} of {patches.length} patches
      </p>
      {shown.length === 0 ? (
        <div className="flex flex-col items-start gap-2 rounded-card bg-panel p-3">
          <p className="text-fg-muted text-meta">No patch matches these filters.</p>
          <Button size="sm" onClick={clear}>
            Clear filters
          </Button>
        </div>
      ) : (
        <div className="flex max-h-[24rem] flex-col gap-3 overflow-y-auto p-0.5">
          {GROUP_ORDER.map((group) => {
            const members = groups.get(group);
            if (!members) return null;

            return (
              <GroupSection
                key={group}
                group={group}
                collapsible={group === "earlier" && filter.group === "all"}
                forceOpen={filter.query.trim() !== ""}
                patches={members}
                selectedId={selectedId}
                onChoose={onChoose}
              />
            );
          })}
        </div>
      )}
    </div>
  );
}

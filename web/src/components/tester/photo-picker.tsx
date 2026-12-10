import { cn, SegmentedControl } from "@neel-ui/react";
import type { Catalog, GallerySplit, Objective } from "../../api/photoreal-schema";
import { availableSplits, galleryPhotos, type PhotoChoice, type UploadedImage } from "./selection";
import { UploadButton } from "./upload-button";

const SPLIT_LABELS: Record<GallerySplit, string> = { test: "Test", val: "Val", stock: "Stock" };

const TILE =
  "relative aspect-square w-full overflow-hidden rounded-md bg-panel outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-primary motion-reduce:transition-none";

interface TileProps {
  readonly src: string;
  readonly label: string;
  readonly selected: boolean;
  readonly onSelect: () => void;
}

function Tile({ src, label, selected, onSelect }: TileProps) {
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
        src={src}
        alt=""
        loading="lazy"
        draggable={false}
        className={cn(
          "size-full object-cover transition-opacity motion-reduce:transition-none",
          selected ? "opacity-100" : "opacity-80 hover:opacity-100",
        )}
      />
    </button>
  );
}

interface PhotoPickerProps {
  readonly catalog: Catalog;
  readonly objective: Objective | null;
  readonly split: GallerySplit;
  readonly choice: PhotoChoice | null;
  readonly uploaded: UploadedImage | null;
  readonly onSplitChange: (split: GallerySplit) => void;
  readonly onChoose: (choice: PhotoChoice) => void;
  readonly onUploaded: (photo: UploadedImage) => void;
}

export function PhotoPicker({
  catalog,
  objective,
  split,
  choice,
  uploaded,
  onSplitChange,
  onChoose,
  onUploaded,
}: PhotoPickerProps) {
  const splits = availableSplits(catalog, objective);
  const shownSplit = splits.includes(split) ? split : (splits[0] ?? split);
  const photos = galleryPhotos(catalog, objective, shownSplit);
  const kind = objective ? objective.toUpperCase() : "";

  return (
    <section aria-labelledby="photo-heading" className="flex flex-col gap-2">
      <div className="flex min-h-8 items-center justify-between gap-2">
        <h2 id="photo-heading" className="text-fg-muted text-label">
          Photo
        </h2>
        <UploadButton kind="photo" label="Upload photo" onUploaded={onUploaded} />
      </div>
      {splits.length > 1 ? (
        <SegmentedControl
          size="sm"
          fullWidth
          aria-label={`${kind} photo split`}
          options={splits.map((value) => ({ value, label: SPLIT_LABELS[value] }))}
          value={shownSplit}
          onValueChange={onSplitChange}
        />
      ) : null}
      <p className="text-fg-faint text-meta">
        {photos.length} {kind} {SPLIT_LABELS[shownSplit].toLowerCase()} photos
        {objective === "fpi" ? " with a wall, rail or table mount" : " with one clear person"}
      </p>
      <ul
        aria-label={`${kind} ${shownSplit} photos`}
        className="grid max-h-[22rem] grid-cols-4 gap-1.5 overflow-y-auto p-0.5 sm:grid-cols-6 lg:grid-cols-4"
      >
        {uploaded ? (
          <li>
            <Tile
              src={uploaded.previewUrl}
              label={`Uploaded: ${uploaded.name}`}
              selected={choice?.source === "upload"}
              onSelect={() => onChoose({ source: "upload" })}
            />
          </li>
        ) : null}
        {photos.map((photo) => (
          <li key={photo.id}>
            <Tile
              src={photo.thumb_url}
              label={`${photo.label} · ${photo.width}×${photo.height}`}
              selected={choice?.source === "gallery" && choice.id === photo.id}
              onSelect={() => onChoose({ source: "gallery", id: photo.id })}
            />
          </li>
        ))}
      </ul>
    </section>
  );
}

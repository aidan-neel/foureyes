import type { Catalog } from "../../api/photoreal-schema";
import { cx } from "../../lib/cx";
import { galleryPhotos, objectiveOf, type PhotoChoice, type Selection } from "./selection";

interface PhotoTilesProps {
  readonly catalog: Catalog;
  readonly selection: Selection;
  readonly onPick: (photo: PhotoChoice) => void;
}

/** A grid beside the picture, or a strip under it on phones. */
export function PhotoTiles({ catalog, selection, onPick }: PhotoTilesProps) {
  const { photo, uploadedPhoto } = selection;
  const tiles = [
    ...(uploadedPhoto
      ? [
          {
            key: "upload",
            label: uploadedPhoto.name,
            src: uploadedPhoto.previewUrl,
            choice: { source: "upload" } as const,
            chosen: photo?.source === "upload",
          },
        ]
      : []),
    ...galleryPhotos(catalog, objectiveOf(catalog, selection)).map((item) => ({
      key: item.id,
      label: item.label,
      src: item.thumb_url,
      choice: { source: "gallery", id: item.id } as const,
      chosen: photo?.source === "gallery" && photo.id === item.id,
    })),
  ];

  return (
    <div className="no-scrollbar -mx-1 grid grid-cols-4 gap-1.5 py-2 max-md:-mx-4 max-md:flex max-md:overflow-x-auto max-md:px-4 max-md:py-3">
      {tiles.map(({ key, label, src, choice, chosen }) => (
        <button
          key={key}
          type="button"
          aria-label={label}
          aria-pressed={chosen}
          onClick={() => onPick(choice)}
          className={cx(
            "aspect-[3/4] overflow-hidden rounded-md bg-field transition-[scale] duration-150 active:scale-95 max-md:w-18 max-md:shrink-0",
            chosen && "outline-2 outline-offset-1 outline-ink focus-visible:outline-4",
          )}
        >
          <img
            src={src}
            alt=""
            loading="lazy"
            decoding="async"
            className="size-full object-cover"
          />
        </button>
      ))}
    </div>
  );
}

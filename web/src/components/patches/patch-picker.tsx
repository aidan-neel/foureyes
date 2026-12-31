import { MagnifyingGlass, UploadSimple } from "@phosphor-icons/react";
import { useRef, useState } from "react";
import type { GalleryPatch } from "../../api/photoreal-schema";
import { cx } from "../../lib/cx";
import { humanize } from "../../lib/format";
import { patchName } from "../../lib/patch-name";

interface PatchPickerProps {
  readonly patches: readonly GalleryPatch[];
  readonly selected: string | null;
  readonly onPick: (patch: GalleryPatch) => void;
  readonly onUpload?: ((file: File) => void) | undefined;
}

const GROUPS = [
  { title: "Hide people", has: (p: GalleryPatch) => p.objective === "fni" && isPerson(p) },
  { title: "Fake people", has: (p: GalleryPatch) => p.objective === "fpi" && isPerson(p) },
  {
    title: "Other objects",
    has: (p: GalleryPatch) => p.objective === "misclassify" || !isPerson(p),
  },
] as const;

const isPerson = (patch: GalleryPatch) => patch.target_class === "person";

const tileClass =
  "relative aspect-square overflow-hidden rounded-lg bg-field transition-[scale] duration-150 active:scale-95";

function matches(patch: GalleryPatch, query: string) {
  const text = `${patch.name} ${patchName(patch.name)} ${humanize(patch.target_class)}`;
  return query
    .toLowerCase()
    .split(/\s+/)
    .every((word) => text.toLowerCase().includes(word));
}

export function PatchPicker({ patches, selected, onPick, onUpload }: PatchPickerProps) {
  const [query, setQuery] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);
  const found = patches.filter((patch) => matches(patch, query.trim()));

  return (
    <div className="flex flex-col gap-4">
      <div className="flex gap-2">
        <label className="flex h-8 min-w-0 flex-1 items-center gap-2 rounded-lg bg-field px-2.5 text-dim focus-within:outline-2 focus-within:outline-ink max-md:h-11 max-md:rounded-xl max-md:px-3.5">
          <MagnifyingGlass size={14} aria-hidden className="shrink-0" />
          <input
            type="search"
            aria-label="Search patches"
            placeholder="Search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            className="w-full min-w-0 bg-transparent text-ink outline-none placeholder:text-faint max-md:text-[16px] [&::-webkit-search-cancel-button]:hidden"
          />
        </label>
        {onUpload ? (
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="flex h-8 items-center gap-1.5 rounded-lg bg-field px-3 font-medium text-ink transition-colors duration-100 hover:bg-active max-md:h-11 max-md:rounded-xl max-md:px-4 max-md:text-[15px]"
          >
            <UploadSimple size={14} aria-hidden />
            Upload
          </button>
        ) : null}
      </div>
      <input
        ref={fileRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onUpload?.(file);
        }}
      />
      {found.length === 0 ? <p className="py-6 text-center text-dim">No patches found</p> : null}
      {GROUPS.map(({ title, has }) => {
        const members = found.filter(has);
        if (members.length === 0) return null;
        return (
          <section key={title} className="flex flex-col gap-2">
            <h3 className="font-medium text-dim max-md:text-[15px]">{title}</h3>
            <div className="grid grid-cols-5 gap-2 max-md:grid-cols-4">
              {members.map((patch) => (
                <button
                  key={patch.id}
                  type="button"
                  title={patchName(patch.name)}
                  aria-label={patchName(patch.name)}
                  aria-pressed={patch.id === selected}
                  onClick={() => onPick(patch)}
                  className={cx(
                    tileClass,
                    patch.id === selected &&
                      "outline-2 outline-offset-2 outline-ink focus-visible:outline-4",
                  )}
                >
                  <img
                    src={patch.thumb_url}
                    alt=""
                    loading="lazy"
                    decoding="async"
                    className="size-full object-cover"
                  />
                </button>
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}

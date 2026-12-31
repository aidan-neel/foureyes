import { CaretDown } from "@phosphor-icons/react";
import { Popover, PopoverContent, PopoverTrigger } from "@ui-sdk/react/popover";
import { useState } from "react";
import type { GalleryPatch } from "../../api/photoreal-schema";
import { cx } from "../../lib/cx";
import { useIsPhone } from "../../lib/use-media";
import { panelClass } from "../ui/fields";
import { Sheet } from "../ui/sheet";
import { PatchPicker } from "./patch-picker";

interface PatchFieldProps {
  readonly patches: readonly GalleryPatch[];
  readonly selected: string | null;
  readonly name: string;
  readonly detail: string;
  readonly thumb: string | null;
  readonly onPick: (patch: GalleryPatch) => void;
  readonly onUpload?: ((file: File) => void) | undefined;
}

const rowClass =
  "-mx-2 flex items-center gap-3 rounded-xl p-2 text-left transition-colors duration-100 hover:bg-field data-open:bg-field touch:text-[15px] touch:leading-[22px]";

/** The chosen patch, which opens the full gallery: a popover, or a sheet on phones. */
export function PatchField({ name, detail, thumb, onPick, onUpload, ...picker }: PatchFieldProps) {
  const [open, setOpen] = useState(false);
  const isPhone = useIsPhone();

  const row = (
    <>
      {thumb ? (
        <img src={thumb} alt="" className="size-11 shrink-0 rounded-lg object-cover" />
      ) : (
        <span className="size-11 shrink-0 rounded-lg bg-field" />
      )}
      <span className="min-w-0 flex-1">
        <span className="block truncate font-medium text-ink">{name}</span>
        <span className="block truncate text-dim">{detail}</span>
      </span>
      <CaretDown size={12} aria-hidden className="shrink-0 text-dim" />
    </>
  );
  const gallery = (
    <PatchPicker
      {...picker}
      onPick={(patch) => {
        onPick(patch);
        setOpen(false);
      }}
      onUpload={
        onUpload &&
        ((file) => {
          onUpload(file);
          setOpen(false);
        })
      }
    />
  );

  if (isPhone) {
    return (
      <>
        <button type="button" className={rowClass} onClick={() => setOpen(true)}>
          {row}
        </button>
        <Sheet title="Patches" open={open} onOpenChange={setOpen}>
          {gallery}
        </Sheet>
      </>
    );
  }
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger className={rowClass}>{row}</PopoverTrigger>
      <PopoverContent
        side="left"
        align="start"
        sideOffset={20}
        collisionPadding={16}
        aria-label="Patches"
        className={cx(panelClass, "max-h-[min(560px,80dvh)] w-[332px] overflow-y-auto p-4")}
      >
        {gallery}
      </PopoverContent>
    </Popover>
  );
}

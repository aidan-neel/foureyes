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
  "group flex w-full items-center gap-3 py-2.5 text-left touch:text-[15px] touch:leading-[22px]";

/** The chosen patch, which opens the full gallery: a popover, or a sheet on phones. */
export function PatchField({ name, detail, thumb, onPick, onUpload, ...picker }: PatchFieldProps) {
  const [open, setOpen] = useState(false);
  const isPhone = useIsPhone();

  const row = (
    <>
      {thumb ? (
        <img
          src={thumb}
          alt=""
          className="size-10 shrink-0 rounded-md border border-line object-cover touch:size-12"
        />
      ) : (
        <span className="size-10 shrink-0 rounded-md bg-field" />
      )}
      <span className="min-w-0 flex-1">
        <span className="block truncate text-ink">{name}</span>
        <span className="block truncate text-dim">{detail}</span>
      </span>
      <span className="cap flex h-7 shrink-0 items-center rounded-md px-2.5 touch:h-11 touch:rounded-[10px] touch:px-4">
        <span className="md:touch:hidden">Change</span>
        <CaretDown aria-hidden className="hidden size-3.5 md:touch:block" />
      </span>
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
        sideOffset={24}
        collisionPadding={16}
        aria-label="Patches"
        className={cx(panelClass, "max-h-[min(560px,80dvh)] w-[332px] overflow-y-auto p-4")}
      >
        {gallery}
      </PopoverContent>
    </Popover>
  );
}

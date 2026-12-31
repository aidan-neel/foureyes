import { UploadSimple } from "@phosphor-icons/react";
import { useRef } from "react";
import type { Catalog } from "../../api/photoreal-schema";
import { cmToInches, formatMeasure } from "../../lib/format";
import { patchName } from "../../lib/patch-name";
import { PatchField } from "../patches/patch-field";
import { Section, SliderField } from "../ui/fields";
import { Segmented } from "../ui/segmented";
import { PhotoTiles } from "./photo-tiles";
import { defaultSideCm, PRINTED_SIDE_IN, selectedPatch, sizeAppliesTo } from "./selection";
import type { Tester } from "./use-tester";

const GOALS = [
  { value: "fni", label: "Hide people" },
  { value: "fpi", label: "Fake people" },
] as const;

interface SetupProps {
  readonly catalog: Catalog;
  readonly tester: Tester;
}

const inches = (value: number) => `${Math.round(value)} in`;

function PatchSetup({ catalog, tester }: SetupProps) {
  const { selection, change, uploading } = tester;
  const patch = selectedPatch(catalog, selection);
  const own = selection.patch?.source === "upload" ? selection.uploadedPatch : null;
  const goal = GOALS.find(({ value }) => value === (patch?.render_objective ?? own?.objective));
  const side = selection.printedSizeIn ?? cmToInches(defaultSideCm(catalog, selection));
  const range = patch?.board_side_cm_range?.map(cmToInches);
  const outside = range && (side < Math.floor(range[0] ?? 0) || side > Math.ceil(range[1] ?? 0));

  return (
    <Section title="Patch">
      <PatchField
        patches={catalog.patches}
        selected={patch?.id ?? null}
        name={patch ? patchName(patch.name) : (own?.name ?? "Choose")}
        detail={uploading === "patch" ? "Uploading" : (goal?.label ?? "")}
        thumb={patch?.thumb_url ?? own?.previewUrl ?? null}
        onPick={({ id }) => change({ patch: { source: "gallery", id }, printedSizeIn: null })}
        onUpload={(file) => void tester.uploadFile("patch", file)}
      />
      {own ? (
        <Segmented
          label="Goal"
          fill
          options={GOALS}
          value={own.objective}
          onChange={tester.setObjective}
        />
      ) : null}
      {patch?.caveats.map((caveat) => (
        <p key={caveat} className="text-pretty text-dim">
          {caveat.replace(" — ", ": ")}
        </p>
      ))}
      {sizeAppliesTo(catalog, selection) ? (
        <SliderField
          label="Print size"
          value={Math.round(side)}
          min={PRINTED_SIDE_IN.min}
          max={PRINTED_SIDE_IN.max}
          format={inches}
          onChange={(printedSizeIn) => change({ printedSizeIn })}
        />
      ) : null}
      {outside ? (
        <p className="fade-in text-dim">
          Made for {range.map((value) => formatMeasure(Math.round(value))).join(" to ")} in
        </p>
      ) : null}
    </Section>
  );
}

function PhotoSetup({ catalog, tester }: SetupProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  return (
    <Section
      title="Photo"
      action={
        <button
          type="button"
          disabled={tester.uploading === "photo"}
          onClick={() => fileRef.current?.click()}
          className="-mr-2 flex h-7 items-center gap-1.5 rounded-lg px-2 font-medium text-dim transition-colors duration-100 hover:bg-field hover:text-ink disabled:opacity-45 max-md:h-11 max-md:text-[15px]"
        >
          <UploadSimple aria-hidden className="size-3.5 max-md:size-4" />
          {tester.uploading === "photo" ? "Uploading" : "Upload"}
        </button>
      }
    >
      <input
        ref={fileRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void tester.uploadFile("photo", file);
        }}
      />
      <PhotoTiles
        catalog={catalog}
        selection={tester.selection}
        onPick={(photo) => tester.change({ photo })}
      />
    </Section>
  );
}

export { PatchSetup, PhotoSetup };

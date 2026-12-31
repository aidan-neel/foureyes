import { useState } from "react";
import { getPhotorealCatalog } from "../../api/client";
import type { Catalog } from "../../api/photoreal-schema";
import { useResource } from "../../hooks/use-resource";
import { useIsPhone } from "../../lib/use-media";
import { Button } from "../ui/button";
import { Segmented } from "../ui/segmented";
import { Loaded } from "../ui/status";
import { Fit, Pair } from "./pictures";
import { Benchmark, VerdictTable } from "./results";
import { Scene, type Side } from "./scene";
import type { Selection } from "./selection";
import { PatchSetup, PhotoSetup } from "./setup";
import { useTester } from "./use-tester";
import { headline } from "./verdict";

const SIDES = [
  { value: "clean", label: "Clean" },
  { value: "patched", label: "Patched" },
] as const;

function chosenPicture(catalog: Catalog, { photo, uploadedPhoto }: Selection) {
  if (photo?.source === "upload" && uploadedPhoto) {
    const { previewUrl: src, width, height } = uploadedPhoto;
    return { src, width, height };
  }
  if (photo?.source !== "gallery") return null;
  const found = catalog.photos.find((item) => item.id === photo.id);
  if (!found) return null;
  const { width, height } = found;
  return { src: `/api/photoreal/photos/${encodeURIComponent(found.id)}/image`, width, height };
}

function Tester({ catalog }: { readonly catalog: Catalog }) {
  const tester = useTester(catalog);
  const { result, pending } = tester;
  const isPhone = useIsPhone();
  const [shown, setShown] = useState(catalog.eval_models[0] ?? "");
  const [side, setSide] = useState<Side>("patched");
  const model = result?.models.find((item) => item.model === shown) ?? result?.models[0] ?? null;
  const picture = chosenPicture(catalog, tester.selection);

  const plain = picture ? (
    <Fit
      width={picture.width}
      height={picture.height}
      className="rounded-[10px] max-md:rounded-none"
    >
      <img
        key={picture.src}
        src={picture.src}
        alt="Chosen"
        className="fade-in absolute inset-0 size-full object-cover"
      />
    </Fit>
  ) : null;
  const renderButton = (
    <Button variant="key" disabled={!tester.canRender} onClick={tester.render} className="w-full">
      {pending ? "Rendering" : "Render"}
    </Button>
  );
  const tables = result ? (
    <div className="view-in grid shrink-0 gap-x-10 gap-y-6 xl:grid-cols-2">
      <VerdictTable result={result} shown={model?.model ?? ""} onShow={setShown} />
      {result.patch ? <Benchmark patch={result.patch} heldOut={catalog.held_out_model} /> : null}
    </div>
  ) : null;
  const title = (
    <h1
      key={result ? headline(result) : "photo"}
      role="status"
      className="fade-in truncate text-title font-semibold max-md:text-[17px]"
    >
      {result ? headline(result) : "Photo"}
    </h1>
  );

  if (isPhone) {
    return (
      <div className="flex h-full flex-col">
        <header className="flex h-13 shrink-0 items-center px-5">{title}</header>
        <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto overscroll-contain pb-6">
          <div aria-busy={pending} className="flex h-[46dvh] shrink-0 flex-col">
            {result ? (
              <Fit width={result.width} height={result.height}>
                <Scene result={result} model={model} side={side} />
              </Fit>
            ) : (
              plain
            )}
          </div>
          <div className="flex flex-col gap-6 px-5">
            {result ? (
              <Segmented
                label="Picture"
                options={SIDES}
                value={side}
                onChange={setSide}
                className="-mt-3 justify-center"
              />
            ) : null}
            {tables}
            <PhotoSetup catalog={catalog} tester={tester} />
            <PatchSetup catalog={catalog} tester={tester} />
          </div>
        </div>
        <div className="shrink-0 px-5 py-3 shadow-[0_-0.5px_0_var(--line)]">{renderButton}</div>
      </div>
    );
  }
  return (
    <div className="flex h-full">
      <section
        aria-label="Result"
        aria-busy={pending}
        className="flex min-w-0 flex-1 flex-col gap-3 overflow-y-auto p-4"
      >
        <header className="flex h-8 shrink-0 items-center">{title}</header>
        <div className="flex min-h-80 flex-1 flex-col">
          {result ? <Pair result={result} model={model} /> : plain}
        </div>
        {tables}
      </section>
      <aside
        aria-label="Setup"
        className="flex w-[304px] shrink-0 flex-col shadow-[-0.5px_0_0_var(--line)] max-lg:w-[272px]"
      >
        <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto p-4">
          <PatchSetup catalog={catalog} tester={tester} />
          <PhotoSetup catalog={catalog} tester={tester} />
        </div>
        <div className="shrink-0 p-4 shadow-[0_-0.5px_0_var(--line)]">{renderButton}</div>
      </aside>
    </div>
  );
}

export function PhotoView() {
  const { state, reload } = useResource(getPhotorealCatalog);
  return (
    <Loaded state={state} label="photos" onRetry={() => void reload()}>
      {(catalog) => <Tester catalog={catalog} />}
    </Loaded>
  );
}

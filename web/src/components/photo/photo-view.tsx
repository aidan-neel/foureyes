import { useState } from "react";
import { getPhotorealCatalog, photoUrl } from "../../api/client";
import type { Catalog } from "../../api/photoreal-schema";
import { useResource } from "../../hooks/use-resource";
import { cx } from "../../lib/cx";
import { useIsPhone } from "../../lib/use-media";
import { Button } from "../ui/button";
import { Segmented } from "../ui/segmented";
import { SidePanel } from "../ui/side-panel";
import { Loaded } from "../ui/status";
import { TopBar, titleClass } from "../ui/top-bar";
import { Fit, Pair } from "./pictures";
import { Benchmark, VerdictCards } from "./results";
import { Scene, type Side } from "./scene";
import { type Selection, selectedPatch } from "./selection";
import { PatchSetup, PhotoSetup } from "./setup";
import { useTester } from "./use-tester";
import { headline } from "./verdict";

const SIDES = [
  { value: "clean", label: "Clean" },
  { value: "patched", label: "Patched" },
] as const;

const pictureClass = "transition-opacity duration-200 aria-busy:opacity-60";
const PHONE_HEIGHT = "46dvh";
const DESK_HEIGHT = "max(240px, 100dvh - 274px)";
const PAIR_HEIGHT = "max(240px, 100dvh - 384px)";

function chosenPicture(catalog: Catalog, { photo, uploadedPhoto }: Selection) {
  if (photo?.source === "upload" && uploadedPhoto) {
    const { previewUrl: src, width, height } = uploadedPhoto;
    return { src, thumb: src, width, height };
  }
  if (photo?.source !== "gallery") return null;
  const found = catalog.photos.find((item) => item.id === photo.id);
  if (!found) return null;
  const { width, height, thumb_url: thumb } = found;
  const src = photoUrl(found.id);
  return { src, thumb, width, height };
}

const photoLabel = (catalog: Catalog, { photo, uploadedPhoto }: Selection) =>
  photo?.source === "gallery"
    ? catalog.photos.find(({ id }) => id === photo.id)?.label
    : uploadedPhoto?.name;

function Tester({ catalog }: { readonly catalog: Catalog }) {
  const tester = useTester(catalog);
  const { result, pending } = tester;
  const isPhone = useIsPhone();
  const [shown, setShown] = useState(catalog.eval_models[0] ?? "");
  const [side, setSide] = useState<Side>("patched");
  const model = result?.models.find((item) => item.model === shown) ?? result?.models[0] ?? null;
  const patch = selectedPatch(catalog, tester.selection);
  const picture = chosenPicture(catalog, tester.selection);

  const plain = picture ? (
    <Fit
      width={picture.width}
      height={picture.height}
      maxHeight={isPhone ? PHONE_HEIGHT : DESK_HEIGHT}
      className="photo-morph"
    >
      <img src={picture.thumb} alt="" className="absolute inset-0 size-full object-cover" />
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
  const cards = result ? (
    <VerdictCards result={result} shown={model?.model ?? ""} onShow={setShown} />
  ) : null;
  const benchmark = patch ? <Benchmark patch={patch} heldOut={catalog.held_out_model} /> : null;
  const bar = (
    <TopBar
      title={
        <h1
          key={result ? headline(result) : "photo"}
          role="status"
          className={cx("fade-in", titleClass)}
        >
          {result ? headline(result) : "Photo"}
        </h1>
      }
      detail={photoLabel(catalog, tester.selection)}
    />
  );

  if (isPhone) {
    return (
      <div className="flex h-full flex-col">
        {bar}
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain pb-6">
          <div aria-busy={pending} className={cx("flex shrink-0 bg-stage", pictureClass)}>
            {result ? (
              <Fit
                key={result.patched_image}
                width={result.width}
                height={result.height}
                maxHeight={PHONE_HEIGHT}
              >
                <Scene result={result} model={model} side={side} />
              </Fit>
            ) : (
              plain
            )}
          </div>
          <div className="flex flex-col gap-4 px-4 pt-3">
            {result ? (
              <Segmented label="Picture" options={SIDES} value={side} onChange={setSide} fill />
            ) : null}
            {cards}
            <PhotoSetup catalog={catalog} tester={tester} />
            <PatchSetup catalog={catalog} tester={tester} />
            {benchmark}
          </div>
        </div>
        <div className="shrink-0 border-t border-line px-4 py-3">{renderButton}</div>
      </div>
    );
  }
  return (
    <div className="flex h-full">
      <section aria-label="Result" className="flex min-w-0 flex-1 flex-col">
        {bar}
        <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto px-4 pb-4">
          {cards}
          <div aria-busy={pending} className={cx("flex shrink-0", pictureClass)}>
            {result ? (
              <Pair
                key={result.patched_image}
                result={result}
                model={model}
                maxHeight={PAIR_HEIGHT}
              />
            ) : (
              plain
            )}
          </div>
          {benchmark}
        </div>
      </section>
      <SidePanel label="Setup" footer={renderButton}>
        <PatchSetup catalog={catalog} tester={tester} />
        <PhotoSetup catalog={catalog} tester={tester} />
      </SidePanel>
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

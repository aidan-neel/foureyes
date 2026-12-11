import type {
  Catalog,
  GalleryPatch,
  GalleryPhoto,
  GallerySplit,
  Objective,
  RenderRequest,
} from "../../api/photoreal-schema";
import { inchesToCm } from "../../lib/format";

export interface UploadedImage {
  readonly uploadId: string;
  readonly name: string;
  readonly previewUrl: string;
  readonly width: number;
  readonly height: number;
}

export interface UploadedPatch extends UploadedImage {
  readonly objective: Objective;
}

export type PatchChoice =
  | { readonly source: "gallery"; readonly id: string }
  | { readonly source: "upload" };

export type PhotoChoice =
  | { readonly source: "gallery"; readonly id: string }
  | { readonly source: "upload" };

export interface Selection {
  readonly patch: PatchChoice | null;
  readonly photo: PhotoChoice | null;
  readonly split: GallerySplit;
  readonly uploadedPatch: UploadedPatch | null;
  readonly uploadedPhoto: UploadedImage | null;
  /** Printed side in inches: `null` uses the patch's own size, `undefined` is an invalid entry. */
  readonly printedSizeIn: number | null | undefined;
}

/** Board sizes offered as one-tap presets, in inches. */
export const PRINTED_SIZE_PRESETS_IN: readonly number[] = [12, 18, 24, 32, 40];

/** The server accepts printed sides between these bounds, in cm. */
export const PRINTED_SIDE_MIN_CM = 10;
export const PRINTED_SIDE_MAX_CM = 150;

/** Uploaded patches render at the benchmark's 40 in board unless a size is chosen. */
export const UPLOAD_DEFAULT_SIDE_CM = 101.6;

const SPLITS: readonly GallerySplit[] = ["test", "val", "stock"];

export const OBJECTIVE_NAMES: Record<Objective, string> = {
  fni: "FNI handheld poster",
  fpi: "FPI wall poster",
};

export function objectiveOf(catalog: Catalog, selection: Selection): Objective | null {
  const { patch, uploadedPatch } = selection;
  if (!patch) return null;
  if (patch.source === "upload") return uploadedPatch?.objective ?? null;

  return catalog.patches.find((item) => item.id === patch.id)?.render_objective ?? null;
}

export const galleryPhotos = (catalog: Catalog, objective: Objective | null, split: GallerySplit) =>
  catalog.photos.filter((photo) => photo.split === split && photo.objective === objective);

export const availableSplits = (catalog: Catalog, objective: Objective | null) =>
  SPLITS.filter((split) => galleryPhotos(catalog, objective, split).length > 0);

const photoById = (catalog: Catalog, id: string): GalleryPhoto | undefined =>
  catalog.photos.find((photo) => photo.id === id);

function photoFits(catalog: Catalog, photo: PhotoChoice | null, objective: Objective | null) {
  if (!photo) return false;
  if (photo.source === "upload") return true;

  const found = photoById(catalog, photo.id);
  return found?.objective === objective;
}

export function selectedPatch(catalog: Catalog, selection: Selection): GalleryPatch | null {
  const { patch } = selection;
  if (patch?.source !== "gallery") return null;

  return catalog.patches.find((item) => item.id === patch.id) ?? null;
}

/** Whether a printed size can be chosen: shirt prints follow the torso, so they cannot. */
export function sizeAppliesTo(catalog: Catalog, selection: Selection): boolean {
  const patch = selectedPatch(catalog, selection);
  if (!patch) return true;

  return !(patch.media === "cloth" && patch.render_objective !== "fpi");
}

/** The patch's own printed side in cm, before any tester override. */
export function defaultSideCm(catalog: Catalog, selection: Selection): number {
  return selectedPatch(catalog, selection)?.physical_side_cm ?? UPLOAD_DEFAULT_SIDE_CM;
}

/** The printed side in cm the next render would use, when the entry is valid. */
export function effectiveSideCm(catalog: Catalog, selection: Selection): number | null {
  const { printedSizeIn } = selection;
  if (printedSizeIn === undefined) return null;
  if (printedSizeIn === null) return defaultSideCm(catalog, selection);

  return inchesToCm(printedSizeIn);
}

export function reconcile(catalog: Catalog, selection: Selection): Selection {
  const objective = objectiveOf(catalog, selection);
  const settled: Selection =
    !sizeAppliesTo(catalog, selection) && selection.printedSizeIn !== null
      ? { ...selection, printedSizeIn: null }
      : selection;
  if (photoFits(catalog, settled.photo, objective)) return settled;

  const splits = availableSplits(catalog, objective);
  const split = splits.includes(settled.split) ? settled.split : (splits[0] ?? "test");
  const first = galleryPhotos(catalog, objective, split)[0];

  return { ...settled, split, photo: first ? { source: "gallery", id: first.id } : null };
}

export function initialSelection(catalog: Catalog): Selection {
  const patch = catalog.patches[0];
  const empty: Selection = {
    patch: patch ? { source: "gallery", id: patch.id } : null,
    photo: null,
    split: "test",
    uploadedPatch: null,
    uploadedPhoto: null,
    printedSizeIn: null,
  };

  return reconcile(catalog, empty);
}

export function renderRequest(catalog: Catalog, selection: Selection): RenderRequest | null {
  const { patch, photo, uploadedPatch, uploadedPhoto, printedSizeIn } = selection;
  if (!patch || !photo || !photoFits(catalog, photo, objectiveOf(catalog, selection))) return null;
  if (printedSizeIn === undefined) return null;

  const sideCm =
    printedSizeIn === null ? undefined : Math.round(inchesToCm(printedSizeIn) * 100) / 100;
  if (sideCm !== undefined && (sideCm < PRINTED_SIDE_MIN_CM || sideCm > PRINTED_SIDE_MAX_CM)) {
    return null;
  }

  const patchRef =
    patch.source === "gallery"
      ? { source: "gallery" as const, id: patch.id }
      : uploadedPatch && {
          source: "upload" as const,
          upload_id: uploadedPatch.uploadId,
          objective: uploadedPatch.objective,
        };
  const photoRef =
    photo.source === "gallery"
      ? { source: "gallery" as const, id: photo.id }
      : uploadedPhoto && { source: "upload" as const, upload_id: uploadedPhoto.uploadId };

  if (!patchRef || !photoRef) return null;

  return sideCm === undefined
    ? { patch: patchRef, photo: photoRef }
    : { patch: patchRef, photo: photoRef, physical_side_cm: sideCm };
}

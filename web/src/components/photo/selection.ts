import type {
  Catalog,
  GalleryPatch,
  GalleryPhoto,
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
  readonly uploadedPatch: UploadedPatch | null;
  readonly uploadedPhoto: UploadedImage | null;
  /** Printed side in inches. `null` uses the size the patch was made for. */
  readonly printedSizeIn: number | null;
}

/** Whole inches inside the 10 to 150 cm the server accepts. */
export const PRINTED_SIDE_IN = { min: 4, max: 59 } as const;

/** Uploaded patches render at the benchmark's 40 in board unless a size is chosen. */
export const UPLOAD_DEFAULT_SIDE_CM = 101.6;

export function objectiveOf(catalog: Catalog, selection: Selection): Objective | null {
  const { patch, uploadedPatch } = selection;
  if (!patch) return null;
  if (patch.source === "upload") return uploadedPatch?.objective ?? null;

  return catalog.patches.find((item) => item.id === patch.id)?.render_objective ?? null;
}

export const galleryPhotos = (catalog: Catalog, objective: Objective | null) =>
  catalog.photos.filter((photo) => photo.objective === objective);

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

export function reconcile(catalog: Catalog, selection: Selection): Selection {
  const objective = objectiveOf(catalog, selection);
  const settled: Selection =
    !sizeAppliesTo(catalog, selection) && selection.printedSizeIn !== null
      ? { ...selection, printedSizeIn: null }
      : selection;
  if (photoFits(catalog, settled.photo, objective)) return settled;

  const first = galleryPhotos(catalog, objective)[0];

  return { ...settled, photo: first ? { source: "gallery", id: first.id } : null };
}

export function initialSelection(catalog: Catalog): Selection {
  const patch = catalog.patches[0];
  const empty: Selection = {
    patch: patch ? { source: "gallery", id: patch.id } : null,
    photo: null,
    uploadedPatch: null,
    uploadedPhoto: null,
    printedSizeIn: null,
  };

  return reconcile(catalog, empty);
}

export function renderRequest(catalog: Catalog, selection: Selection): RenderRequest | null {
  const { patch, photo, uploadedPatch, uploadedPhoto, printedSizeIn } = selection;
  if (!patch || !photo || !photoFits(catalog, photo, objectiveOf(catalog, selection))) return null;

  const sideCm =
    printedSizeIn === null ? undefined : Math.round(inchesToCm(printedSizeIn) * 100) / 100;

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

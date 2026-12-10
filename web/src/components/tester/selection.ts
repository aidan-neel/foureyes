import type {
  Catalog,
  GalleryPhoto,
  GallerySplit,
  Objective,
  RenderRequest,
} from "../../api/photoreal-schema";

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
}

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

export function reconcile(catalog: Catalog, selection: Selection): Selection {
  const objective = objectiveOf(catalog, selection);
  if (photoFits(catalog, selection.photo, objective)) return selection;

  const splits = availableSplits(catalog, objective);
  const split = splits.includes(selection.split) ? selection.split : (splits[0] ?? "test");
  const first = galleryPhotos(catalog, objective, split)[0];

  return { ...selection, split, photo: first ? { source: "gallery", id: first.id } : null };
}

export function initialSelection(catalog: Catalog): Selection {
  const patch = catalog.patches[0];
  const empty: Selection = {
    patch: patch ? { source: "gallery", id: patch.id } : null,
    photo: null,
    split: "test",
    uploadedPatch: null,
    uploadedPhoto: null,
  };

  return reconcile(catalog, empty);
}

export function renderRequest(catalog: Catalog, selection: Selection): RenderRequest | null {
  const { patch, photo, uploadedPatch, uploadedPhoto } = selection;
  if (!patch || !photo || !photoFits(catalog, photo, objectiveOf(catalog, selection))) return null;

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

  return patchRef && photoRef ? { patch: patchRef, photo: photoRef } : null;
}

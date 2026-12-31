import type { GalleryPatch } from "../../api/photoreal-schema";
import { patchName } from "../../lib/patch-name";
import type { LivePatch } from "./geometry";

export const fromGallery = (patch: GalleryPatch): LivePatch => ({
  id: patch.id,
  name: patchName(patch.name),
  src: patch.image_url,
  thumb: patch.thumb_url,
});

/** Read as a data URL, so the patch outlives the file without an object URL to revoke. */
export const fromFile = (file: File) =>
  new Promise<LivePatch>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("The file couldn’t be read."));
    reader.onload = () => {
      const src = String(reader.result);
      resolve({ id: `upload-${file.name}-${file.lastModified}`, name: file.name, src, thumb: src });
    };
    reader.readAsDataURL(file);
  });

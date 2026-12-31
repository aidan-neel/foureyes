import { uploadImage } from "../../api/client";
import type { UploadRole } from "../../api/photoreal-schema";
import type { UploadedImage } from "./selection";

const MAX_BYTES = 10 * 1024 * 1024;
const SIDE_PX = { min: 256, max: 4096 } as const;

async function measure(file: File) {
  try {
    const bitmap = await createImageBitmap(file);
    const { width, height } = bitmap;
    bitmap.close();
    return { width, height };
  } catch {
    throw new Error("The image couldn’t be read.");
  }
}

/** Checks the server's own limits first, so a wrong file never leaves the device. */
async function check(role: UploadRole, file: File) {
  if (file.type !== "image/png" && file.type !== "image/jpeg") {
    throw new Error("Use a PNG or JPEG.");
  }
  if (file.size > MAX_BYTES) throw new Error("The limit is 10 MB.");

  const { width, height } = await measure(file);
  if (role === "patch" && width !== height) {
    throw new Error(`Patches are square. This one is ${width} × ${height}.`);
  }
  if (Math.min(width, height) < SIDE_PX.min) {
    throw new Error(`Each side needs ${SIDE_PX.min} px or more.`);
  }
  if (Math.max(width, height) > SIDE_PX.max) {
    throw new Error(`Each side can be ${SIDE_PX.max} px at most.`);
  }
}

export async function upload(role: UploadRole, file: File): Promise<UploadedImage> {
  await check(role, file);
  const stored = await uploadImage(role, file);
  return {
    uploadId: stored.upload_id,
    name: file.name,
    previewUrl: URL.createObjectURL(file),
    width: stored.width,
    height: stored.height,
  };
}

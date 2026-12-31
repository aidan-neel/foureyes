import { frameSize, type Placement, patchSquare } from "./geometry";

export interface Picture {
  readonly src: string;
  readonly width: number;
  readonly height: number;
}

interface PatchLayer {
  readonly placement: Placement | null;
  readonly patchImage: HTMLImageElement | null;
  readonly patchScale: number;
}

export async function loadImage(src: string): Promise<HTMLImageElement> {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
}

const naturalSize = (from: HTMLVideoElement | HTMLImageElement) =>
  from instanceof HTMLVideoElement
    ? frameSize(from.videoWidth, from.videoHeight)
    : frameSize(from.naturalWidth, from.naturalHeight);

/** Draws one frame with the placed patch burned in, the way a printed one would be seen. */
export function drawFrame(
  canvas: HTMLCanvasElement,
  from: HTMLVideoElement | HTMLImageElement,
  { placement, patchImage, patchScale }: PatchLayer,
): Promise<Blob | null> {
  const { width, height } = naturalSize(from);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("This browser can’t draw on a canvas.");

  context.imageSmoothingQuality = "high";
  context.drawImage(from, 0, 0, width, height);
  if (placement && patchImage) {
    const { x, y, side } = patchSquare(placement, patchScale);
    context.drawImage(patchImage, x, y, side, side);
  }
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
}

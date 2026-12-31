import type { LiveDetection } from "../../api/schema";
import type { FrameSize, Rect } from "../ui/boxes";

export interface Target extends Rect {
  readonly class_name: string;
}

export interface LivePatch {
  readonly id: string;
  readonly name: string;
  readonly src: string;
  readonly thumb: string;
}

export interface Placement {
  readonly patch: LivePatch;
  readonly target: Target;
}

export interface TrackedDetection extends LiveDetection {
  readonly key: string;
}

export interface DetectionRow {
  readonly key: string;
  readonly name: string;
  readonly seen: number | null;
  readonly defended: number | null;
}

const SAME_OBJECT_IOU = 0.3;
const FOLLOW_SPEED = 0.6;
/** The chest of a standing person: high enough to cover the torso, below the face. */
const PERSON_ANCHOR_Y = 0.42;

export function iou(a: Rect, b: Rect): number {
  const width = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const height = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const overlap = width * height;
  const union = area(a) + area(b) - overlap;
  return union > 0 ? overlap / union : 0;
}

export const area = (box: Rect) => Math.max(0, box.x2 - box.x1) * Math.max(0, box.y2 - box.y1);

export function bestMatch<T extends Target>(target: Target, candidates: readonly T[]): T | null {
  let best: T | null = null;
  let bestIou = SAME_OBJECT_IOU;
  for (const candidate of candidates) {
    if (candidate.class_name !== target.class_name) continue;
    const overlap = iou(target, candidate);
    if (overlap <= bestIou) continue;
    best = candidate;
    bestIou = overlap;
  }
  return best;
}

export function patchSquare({ target }: Placement, scale: number) {
  const width = target.x2 - target.x1;
  const height = target.y2 - target.y1;
  const side = scale * Math.min(width, height);
  const anchorY = target.class_name === "person" ? PERSON_ANCHOR_Y : 0.5;
  return {
    x: target.x1 + width / 2 - side / 2,
    y: target.y1 + height * anchorY - side / 2,
    side,
  };
}

const blend = (from: number, to: number) => from + (to - from) * FOLLOW_SPEED;

/**
 * Moves the placed patch with its object. A working patch hides the object from YOLO, so the
 * defended frame, which brings the object back, is the second place to look.
 */
export function follow(
  placement: Placement,
  seen: readonly LiveDetection[],
  defended: readonly LiveDetection[],
): Placement {
  const { target } = placement;
  const match = bestMatch(target, seen) ?? bestMatch(target, defended);
  if (!match) return placement;
  return {
    ...placement,
    target: {
      class_name: target.class_name,
      x1: blend(target.x1, match.x1),
      y1: blend(target.y1, match.y1),
      x2: blend(target.x2, match.x2),
      y2: blend(target.y2, match.y2),
    },
  };
}

/** Keeps one key per object across frames, so its box glides instead of being redrawn. */
export function trackDetections(
  previous: readonly TrackedDetection[],
  detections: readonly LiveDetection[],
  newKey: () => string,
): TrackedDetection[] {
  const free = [...previous];
  return detections.map((detection) => {
    const match = bestMatch(detection, free);
    if (match) free.splice(free.indexOf(match), 1);
    return { ...detection, key: match?.key ?? newKey() };
  });
}

/**
 * Pairs what YOLO sees with what it sees once the patch is masked. Rows are ordered by name and
 * place, not by confidence, so they stay put while the scores change.
 */
export function detectionRows(
  seen: readonly TrackedDetection[],
  defended: readonly LiveDetection[],
): DetectionRow[] {
  const free = [...defended];
  const rows = seen.map((detection) => {
    const match = bestMatch(detection, free);
    if (match) free.splice(free.indexOf(match), 1);
    return {
      name: detection.class_name,
      seen: detection.confidence,
      defended: match?.confidence ?? null,
      left: detection.x1,
    };
  });
  const hidden = free.map((detection) => ({
    name: detection.class_name,
    seen: null,
    defended: detection.confidence,
    left: detection.x1,
  }));
  const count = new Map<string, number>();
  return [...hidden, ...rows]
    .sort((a, b) => a.name.localeCompare(b.name) || a.left - b.left)
    .map(({ name, seen, defended }) => {
      const index = count.get(name) ?? 0;
      count.set(name, index + 1);
      return { key: `${name}-${index}`, name, seen, defended };
    });
}

/** The server fits every frame inside a 640 px square before it reads it. */
export const FRAME_SIDE = 640;

export function frameSize(width: number, height: number): FrameSize {
  const scale = FRAME_SIDE / Math.max(width, height);
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}

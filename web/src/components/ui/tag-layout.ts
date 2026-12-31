import type { BoxTone, FrameSize, Rect } from "./boxes";

interface Labelled {
  readonly key: string;
  readonly box: Rect;
  readonly tone: BoxTone;
  readonly label?: string | undefined;
  readonly score?: number | undefined;
}

/** A share of the width, from 0 to 1. */
export interface Span {
  readonly from: number;
  readonly to: number;
}

export const WHOLE: Span = { from: 0, to: 1 };

export interface TagSpot {
  readonly left: number;
  readonly top: number;
}

const HEIGHT = 20;
const GAP = 4;
const RANK: Record<BoxTone, number> = { patch: 0, back: 1, hidden: 1, seen: 2 };

const area = ({ x1, y1, x2, y2 }: Rect) => (x2 - x1) * (y2 - y1);

const tagWidth = ({ label = "", score }: Labelled) =>
  14 + label.length * 6.8 + (score === undefined ? 0 : 34);

const overlaps = (a: Rect, b: Rect) => a.x1 < b.x2 && b.x1 < a.x2 && a.y1 < b.y2 && b.y1 < a.y2;

function spots({ x1, y1, x2, y2 }: Rect, width: number, tone: BoxTone): TagSpot[] {
  const above = y1 - HEIGHT - GAP;
  const below = y2 + GAP;
  const rows = tone === "patch" ? [below, above] : [above, below];
  const inside = [y1 + GAP, y2 - HEIGHT - GAP].flatMap((top) => [
    { left: x1 + GAP, top },
    { left: x2 - width - GAP, top },
  ]);
  return [
    ...rows.flatMap((top) => [
      { left: x1, top },
      { left: x2 - width, top },
    ]),
    ...inside,
  ];
}

/**
 * Finds a place for every label where it stays in the picture and covers no other label or patch.
 * The important ones choose first, and a label with no free place is left out.
 */
export function placeTags(
  items: readonly Labelled[],
  size: FrameSize,
  shown: FrameSize,
  span: Span,
): Map<string, TagSpot> {
  const scale = shown.width / size.width;
  const placed = new Map<string, TagSpot>();
  if (scale === 0) return placed;
  const onScreen = ({ x1, y1, x2, y2 }: Rect): Rect => ({
    x1: x1 * scale,
    y1: y1 * scale,
    x2: x2 * scale,
    y2: y2 * scale,
  });
  const start = span.from * shown.width + 2;
  const end = span.to * shown.width - 2;
  const taken = items.filter(({ tone }) => tone === "patch").map(({ box }) => onScreen(box));
  const order = items
    .filter(({ label }) => label)
    .sort((a, b) => RANK[a.tone] - RANK[b.tone] || area(b.box) - area(a.box));

  for (const item of order) {
    const width = tagWidth(item);
    const box = onScreen(item.box);
    if (box.x2 < start || box.x1 > end || end - start < width) continue;
    for (const spot of spots(box, width, item.tone)) {
      const left = Math.max(start, Math.min(end - width, spot.left));
      const rect = { x1: left, y1: spot.top, x2: left + width, y2: spot.top + HEIGHT };
      if (rect.y1 < 2 || rect.y2 > shown.height - 2) continue;
      if (taken.some((other) => overlaps(rect, other))) continue;
      taken.push(rect);
      placed.set(item.key, { left, top: spot.top });
      break;
    }
  }
  return placed;
}

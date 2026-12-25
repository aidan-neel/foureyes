import type { LiveDetection, LiveFrameResponse } from "../api/schema";

function overlap(a: LiveDetection, b: LiveDetection) {
  const width = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const height = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (width <= 0 || height <= 0) return 0;
  const area = (box: LiveDetection) => (box.x2 - box.x1) * (box.y2 - box.y1);
  return (width * height) / (area(a) + area(b) - width * height);
}

function changes(frame: LiveFrameResponse) {
  if (frame.rescued_detections !== undefined || frame.suppressed_detections !== undefined) {
    return {
      recovered: frame.rescued_detections ?? [],
      suppressed: frame.suppressed_detections ?? [],
    };
  }

  // Pair the strongest overlaps first, consuming each box only once in crowded frames.
  const before = new Set(frame.before_detections);
  const after = new Set(frame.after_detections);
  const pairs = [];
  for (const a of before) {
    for (const b of after) {
      if (a.class_id !== b.class_id) continue;
      const iou = overlap(a, b);
      if (iou >= 0.35) pairs.push({ a, b, iou });
    }
  }
  for (const { a, b } of pairs.sort((a, b) => b.iou - a.iou)) {
    if (!before.has(a) || !after.has(b)) continue;
    before.delete(a);
    after.delete(b);
  }
  return { recovered: [...after], suppressed: [...before] };
}

function summarize(boxes: LiveDetection[]) {
  const groups = new Map<number, { label: string; count: number; peak: number }>();
  for (const box of boxes) {
    const group = groups.get(box.class_id) ?? { label: box.class_name, count: 0, peak: 0 };
    group.count++;
    group.peak = Math.max(group.peak, box.confidence);
    groups.set(box.class_id, group);
  }
  return [...groups];
}

export function DetectionDiffBar({ frame }: { readonly frame: LiveFrameResponse }) {
  if (!frame.flagged) return null;
  const diff = changes(frame);
  if (!diff.recovered.length && !diff.suppressed.length) return null;

  return (
    <ul aria-label="Detection changes" className="flex flex-wrap gap-2 sm:ml-auto">
      {(["recovered", "suppressed"] as const).flatMap((kind) => {
        const recovered = kind === "recovered";
        const sign = recovered ? "+" : "−";
        const tone = recovered
          ? "bg-emerald-500/12 text-emerald-300 [[data-appearance=light]_&]:text-emerald-800"
          : "bg-rose-500/12 text-rose-300 [[data-appearance=light]_&]:text-rose-800";
        return summarize(diff[kind]).map(([id, { label, count, peak }]) => (
          <li
            key={`${kind}-${id}`}
            className={`inline-flex items-center gap-2 rounded-full px-2.5 py-1 font-medium text-meta tabular-nums motion-safe:transition-[opacity,translate] motion-safe:duration-150 motion-safe:starting:translate-y-0.5 motion-safe:starting:opacity-0 ${tone}`}
          >
            {sign}
            {count} {label} {kind}
            <span title="Largest confidence change in percentage points, counting an absent detection as zero">
              {sign}
              {(peak * 100).toFixed(1)} pp
            </span>
          </li>
        ));
      })}
    </ul>
  );
}

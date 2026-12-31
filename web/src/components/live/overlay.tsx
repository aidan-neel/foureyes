import type { CSSProperties } from "react";
import { cx } from "../../lib/cx";
import { boxClass, boxStyle, type FrameSize, type Rect, Tag } from "../ui/boxes";
import { area, patchSquare, type Target } from "./geometry";
import type { LiveSession } from "./use-live-session";

interface OverlayProps {
  readonly size: FrameSize;
  readonly session: LiveSession;
  readonly patchScale: number;
  readonly showBoxes: boolean;
  readonly onPlace: (target: Target) => void;
}

const MAX_GLIDE_MS = 200;

export function Overlay({ size, session, patchScale, showBoxes, onPlace }: OverlayProps) {
  const { detections, placement, frame, frameGap } = session;
  const place = (box: Rect) => boxStyle(box, size);
  const glide = {
    "--glide": `${Math.min(MAX_GLIDE_MS, Math.round(frameGap ?? 0))}ms`,
  } as CSSProperties;
  // The smallest box goes last, so an object in front of a person can still be tapped.
  const boxes = showBoxes ? [...detections].sort((a, b) => area(b) - area(a)) : [];
  const patch = placement ? patchSquare(placement, patchScale) : null;

  return (
    <div className="absolute inset-0 overflow-hidden" style={glide}>
      {placement && patch ? (
        <img
          key={placement.patch.id}
          src={placement.patch.src}
          alt={`Patch on ${placement.target.class_name}`}
          className="patch-in glide absolute"
          style={place({
            x1: patch.x,
            y1: patch.y,
            x2: patch.x + patch.side,
            y2: patch.y + patch.side,
          })}
        />
      ) : null}
      {boxes.map((box) => (
        <button
          key={box.key}
          type="button"
          aria-label={`Place patch on ${box.class_name}`}
          onClick={() => onPlace(box)}
          style={place(box)}
          className={cx(boxClass.seen, "box-in glide hover:bg-white/10 active:bg-white/20")}
        >
          <Tag tone="seen" score={box.confidence}>
            {box.class_name}
          </Tag>
        </button>
      ))}
      {frame?.flagged
        ? frame.tracked_boxes.map((box) => (
            <div
              key={box.track_id}
              style={place(box)}
              className={cx(boxClass.patch, "box-in glide pointer-events-none")}
            >
              <Tag tone="patch" low>
                Patch
              </Tag>
            </div>
          ))
        : null}
    </div>
  );
}

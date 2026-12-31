import type { CSSProperties } from "react";
import { cx } from "../../lib/cx";
import { boxClass, boxStyle, type FrameSize, type Rect, Tag } from "../ui/boxes";
import { area, bestMatch, patchSquare, type Target } from "./geometry";
import type { LiveSession } from "./use-live-session";

interface OverlayProps {
  readonly size: FrameSize;
  readonly session: LiveSession;
}

const MAX_GLIDE_MS = 200;

const glideStyle = (frameGap: number | null) =>
  ({
    "--glide": `${Math.min(MAX_GLIDE_MS, Math.round(frameGap ?? 0))}ms`,
  }) as CSSProperties;

interface CameraOverlayProps extends OverlayProps {
  readonly patchScale: number;
  readonly showBoxes: boolean;
  /** Missing for a stream, where the server reads the frame and nothing can be placed on it. */
  readonly onPlace?: ((target: Target) => void) | undefined;
}

export function CameraOverlay({
  size,
  session,
  patchScale,
  showBoxes,
  onPlace,
}: CameraOverlayProps) {
  const { detections, placement, frame, frameGap } = session;
  const place = (box: Rect) => boxStyle(box, size);
  // The smallest box goes last, so an object in front of a person can still be tapped.
  const boxes = showBoxes ? [...detections].sort((a, b) => area(b) - area(a)) : [];
  const patch = placement ? patchSquare(placement, patchScale) : null;

  return (
    <div className="absolute inset-0 overflow-hidden" style={glideStyle(frameGap)}>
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
          disabled={!onPlace}
          onClick={() => onPlace?.(box)}
          style={place(box)}
          className={cx(
            boxClass.seen,
            "box-in glide enabled:hover:bg-white/10 enabled:active:bg-white/20",
          )}
        >
          <Tag tone="seen" box={box} size={size} score={box.confidence}>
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
              <Tag tone="patch" box={box} size={size} low>
                Patch
              </Tag>
            </div>
          ))
        : null}
    </div>
  );
}

/** What YOLO sees once the patch is masked. Objects the patch had hidden are green. */
export function DefendedOverlay({ size, session }: OverlayProps) {
  const { defended, frame, frameGap } = session;
  const rescued = frame?.rescued_detections ?? [];
  return (
    <div
      className="pointer-events-none absolute inset-0 overflow-hidden"
      style={glideStyle(frameGap)}
    >
      {defended.map((box) => {
        const tone = bestMatch(box, rescued) ? "back" : "seen";
        return (
          <div
            key={box.key}
            style={boxStyle(box, size)}
            className={cx(boxClass[tone], "box-in glide")}
          >
            <Tag tone={tone} box={box} size={size} score={box.confidence}>
              {box.class_name}
            </Tag>
          </div>
        );
      })}
    </div>
  );
}

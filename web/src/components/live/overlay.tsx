import type { CSSProperties } from "react";
import { type Boxed, Boxes, boxStyle, type FrameSize } from "../ui/boxes";
import { area, bestMatch, patchSquare, type Target } from "./geometry";
import type { LiveSession } from "./use-live-session";

interface OverlayProps {
  readonly size: FrameSize;
  readonly session: LiveSession;
}

const MAX_GLIDE_MS = 200;

const glideTime = ({ frameGap }: LiveSession) => Math.min(MAX_GLIDE_MS, Math.round(frameGap ?? 0));

const patchBoxes = ({ frame }: LiveSession): Boxed[] =>
  frame?.flagged
    ? frame.tracked_boxes.map((box) => ({
        key: `patch-${box.track_id}`,
        box,
        tone: "patch",
        label: "Patch",
      }))
    : [];

export function PatchOverlay({ size, session }: OverlayProps) {
  return <Boxes size={size} items={patchBoxes(session)} glideMs={glideTime(session)} />;
}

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
  const { detections, placement } = session;
  const patch = placement ? patchSquare(placement, patchScale) : null;
  // The smallest box goes last, so an object in front of a person can still be tapped.
  const seen = showBoxes ? [...detections].sort((a, b) => area(b) - area(a)) : [];
  const items: Boxed[] = seen.map((box) => ({
    key: box.key,
    box,
    tone: "seen",
    label: box.class_name,
    score: box.confidence,
    action: onPlace && {
      label: `Place patch on ${box.class_name}`,
      run: () => onPlace(box),
    },
  }));
  items.push(...patchBoxes(session));

  return (
    <>
      {placement && patch ? (
        <div
          className="pointer-events-none absolute inset-0 overflow-hidden"
          style={{ "--glide": `${glideTime(session)}ms` } as CSSProperties}
        >
          <img
            key={placement.patch.id}
            src={placement.patch.src}
            alt={`Patch on ${placement.target.class_name}`}
            className="patch-in glide absolute"
            style={boxStyle(
              {
                x1: patch.x,
                y1: patch.y,
                x2: patch.x + patch.side,
                y2: patch.y + patch.side,
              },
              size,
            )}
          />
        </div>
      ) : null}
      <Boxes size={size} items={items} glideMs={glideTime(session)} />
    </>
  );
}

/** What YOLO sees once the patch is masked. Objects the patch had hidden are green. */
export function DefendedOverlay({ size, session }: OverlayProps) {
  const rescued = session.frame?.rescued_detections ?? [];
  const items = session.defended.map(
    (box): Boxed => ({
      key: box.key,
      box,
      tone: bestMatch(box, rescued) ? "back" : "seen",
      label: box.class_name,
      score: box.confidence,
    }),
  );
  return <Boxes size={size} items={items} glideMs={glideTime(session)} />;
}

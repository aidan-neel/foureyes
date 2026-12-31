import type { LiveDetection } from "../../api/schema";
import type { StudioModelResult } from "../../api/studio3d-schema";
import { formatSigned, modelLabel } from "../../lib/format";
import { type Boxed, Boxes, type FrameSize } from "../ui/boxes";
import { Row } from "../ui/fields";
import { DataTable } from "../ui/table";
import type { Vision } from "./use-vision";

interface ModelBoxesProps {
  readonly size: FrameSize;
  readonly detections: readonly LiveDetection[] | undefined;
}

export function ModelBoxes({ size, detections = [] }: ModelBoxesProps) {
  const items = detections.map(
    (box): Boxed => ({
      key: `${box.class_name} ${box.x1} ${box.y1} ${box.x2} ${box.y2}`,
      box,
      tone: "seen",
      label: box.class_name,
      score: box.confidence,
    }),
  );
  return <Boxes size={size} items={items} />;
}

interface VisionOverlayProps {
  readonly vision: Vision;
  readonly shown: string;
  readonly heatmap: number;
}

export function VisionOverlay({ vision, shown, heatmap }: VisionOverlayProps) {
  const { frame } = vision;
  if (!frame) return null;
  const image = frame.foureyes?.heatmap_data_url;
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      {image && heatmap > 0 ? (
        <img
          src={image}
          alt=""
          className="absolute inset-0 fade-in size-full"
          style={{ opacity: heatmap }}
        />
      ) : null}
      <ModelBoxes
        size={frame}
        detections={frame.models.find(({ model }) => model === shown)?.detections}
      />
    </div>
  );
}

const topScore = ({ detections }: StudioModelResult) =>
  detections.length === 0
    ? "–"
    : `${Math.round(100 * Math.max(...detections.map((box) => box.confidence)))}%`;

interface VisionResultsProps {
  readonly vision: Vision;
  readonly models: readonly string[];
  readonly shown: string;
  readonly onShow: (model: string) => void;
}

/** Always lists every model, so the panel does not jump when a result arrives. */
export function VisionResults({ vision, models, shown, onShow }: VisionResultsProps) {
  const { frame } = vision;
  return (
    <>
      <DataTable
        label="Detections"
        head={["Model", "People", "Best"]}
        rows={models.map((model) => {
          const result = frame?.models.find((item) => item.model === model);
          return {
            key: model,
            selected: model === shown,
            onSelect: () => onShow(model),
            cells: [
              modelLabel(model),
              result?.person_count ?? "–",
              result ? topScore(result) : "–",
            ],
          };
        })}
      />
      {frame?.foureyes ? (
        <Row label="Patch score">
          <span className={frame.foureyes.flagged ? "text-patch-ink" : undefined}>
            {formatSigned(frame.foureyes.score, 1)}
          </span>
        </Row>
      ) : null}
    </>
  );
}

export function visionText({ frame, live, busy }: Vision) {
  if (!frame) return live || busy ? "Detecting" : "Studio";
  if (frame.foureyes?.flagged) return "Patch found";
  return frame.foureyes ? "No patch" : "Studio";
}

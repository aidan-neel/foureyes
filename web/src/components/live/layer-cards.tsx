import type { LiveFrameResponse } from "../../api/schema";
import { useCalm } from "../../lib/use-calm";
import { ChoiceCard } from "../ui/choice-card";
import { LAYERS, type Layer } from "./options";
import type { LiveSession } from "./use-live-session";

const objects = (count: number) => `${count} ${count === 1 ? "object" : "objects"}`;

const BRANCHES = [
  ["rgb_share", "color"],
  ["yolo_share", "YOLO"],
  ["forensic_share", "noise"],
] as const;

function xrayDetail({ xray }: LiveFrameResponse) {
  if (!xray?.supported) return "3 signals";
  const [share, name] = BRANCHES.map(([key, label]) => [xray[key], label] as const).reduce(
    (best, next) => (next[0] > best[0] ? next : best),
  );
  return `${Math.round(share * 100)}% ${name}`;
}

function layerDetail(layer: Layer, frame: LiveFrameResponse | null, seen: number) {
  if (!frame) return "Loading";
  if (layer === "camera") return objects(seen);
  if (layer === "defended") {
    return objects(frame.flagged ? (frame.after_detections?.length ?? 0) : seen);
  }
  if (layer === "heatmap") return `${Math.round(frame.mask_frac * 100)}% masked`;
  return xrayDetail(frame);
}

interface LayerCardsProps {
  readonly session: LiveSession;
  readonly layer: Layer;
  readonly onChange: (layer: Layer) => void;
}

export function LayerCards({ session, layer, onChange }: LayerCardsProps) {
  const { frame, detections } = useCalm(session);
  return (
    <fieldset aria-label="Layer" className="grid shrink-0 grid-cols-4 gap-2 short:hidden">
      {LAYERS.map(({ value, label }) => (
        <ChoiceCard
          key={value}
          title={label}
          detail={layerDetail(value, frame, detections.length)}
          selected={value === layer}
          onSelect={() => onChange(value)}
        />
      ))}
    </fieldset>
  );
}

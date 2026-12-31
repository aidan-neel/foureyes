import { Eye } from "@phosphor-icons/react";
import { cx } from "../../lib/cx";
import type { Layer } from "./options";
import { layerImage } from "./stage";
import type { LiveSession } from "./use-live-session";

const TILES: readonly { readonly layer: Layer; readonly label: string }[] = [
  { layer: "camera", label: "Camera" },
  { layer: "defended", label: "Defended" },
  { layer: "heatmap", label: "Heatmap" },
  { layer: "xray", label: "X-ray" },
];

interface LayerTilesProps {
  readonly session: LiveSession;
  readonly layer: Layer;
  readonly onChange: (layer: Layer) => void;
  readonly className?: string;
}

/** Every output of the detector at once. The chosen one fills the stage. */
export function LayerTiles({ session, layer, onChange, className }: LayerTilesProps) {
  return (
    <fieldset aria-label="Layer" className={cx("grid gap-1.5", className)}>
      {TILES.map(({ layer: id, label }) => {
        const image = layerImage(session.frame, id);
        return (
          <button
            key={id}
            type="button"
            aria-pressed={id === layer}
            onClick={() => onChange(id)}
            className="group relative min-h-0 overflow-hidden rounded-md bg-field text-left outline-offset-0 aria-pressed:outline-2 aria-pressed:outline-brand"
          >
            {image ? (
              <img src={image} alt="" className="absolute inset-0 size-full object-cover" />
            ) : (
              <Eye
                aria-hidden
                className="absolute inset-0 m-auto size-6 text-dim transition-colors duration-100 group-hover:text-ink"
              />
            )}
            <span
              className={cx(
                "absolute inset-x-0 bottom-0 px-2 pt-4 pb-1 text-small font-medium",
                image ? "bg-linear-to-t from-black/80 to-transparent text-white" : "text-soft",
              )}
            >
              {label}
            </span>
          </button>
        );
      })}
    </fieldset>
  );
}

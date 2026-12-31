import type { LiveXRayPayload } from "../../api/schema";
import { Section } from "../ui/fields";

const BRANCHES = [
  { key: "rgb_share", label: "Color", swatch: "#38d8f8" },
  { key: "yolo_share", label: "YOLO features", swatch: "#fabc26" },
  { key: "forensic_share", label: "Noise forensics", swatch: "#f458a8" },
] as const;

/** Swatches match the tints the server paints into the X-ray picture. */
export function XRayShares({ xray }: { readonly xray: LiveXRayPayload }) {
  if (!xray.supported) {
    return (
      <Section title="X-ray">
        <p className="py-2.5 text-dim">
          This version only reads color. Use v12 or v13 for all three.
        </p>
      </Section>
    );
  }
  return (
    <Section title="X-ray">
      {BRANCHES.map(({ key, label, swatch }) => {
        const percent = Math.round(Math.max(0, Math.min(1, xray[key])) * 100);
        return (
          <div key={key} className="flex flex-col gap-1.5 py-2.5 touch:text-[15px]">
            <span className="flex justify-between text-ink">
              {label}
              <span className="text-dim tabular-nums">{percent}%</span>
            </span>
            <span className="h-1 overflow-hidden rounded-full bg-active">
              <span
                className="block h-full rounded-full transition-[width] duration-200 ease-out"
                style={{ width: `${percent}%`, backgroundColor: swatch }}
              />
            </span>
          </div>
        );
      })}
    </Section>
  );
}

import type { ModelResult, RenderResponse } from "../../api/photoreal-schema";
import { humanize } from "../../lib/format";
import { type Boxed, Boxes } from "../ui/boxes";

export type Side = "clean" | "patched";

interface SceneProps {
  readonly result: RenderResponse;
  readonly model: ModelResult | null;
  readonly side: Side;
}

/** One rendered picture with the boxes of one model. */
export function Scene({ result, model, side }: SceneProps) {
  const patched = side === "patched";
  const people = (patched ? model?.patched_people : model?.clean_people) ?? [];
  const items = people.map(
    (box): Boxed => ({
      key: `${model?.model}-${box.x1}-${box.y1}`,
      box,
      tone: "seen",
      label: humanize(result.target_class),
      score: box.confidence,
    }),
  );
  if (patched && result.objective === "fpi" && result.patch_box) {
    items.unshift({ key: "poster", box: result.patch_box, tone: "patch" });
  }
  if (patched && model?.verdict.kind === "hidden" && result.target_box) {
    items.unshift({ key: "target", box: result.target_box, tone: "hidden", label: "Hidden" });
  }

  return (
    <>
      <img
        src={patched ? result.patched_image : result.clean_image}
        alt={patched ? "With patch" : "Without patch"}
        draggable={false}
        className="absolute inset-0 size-full"
      />
      <Boxes size={result} items={items} />
    </>
  );
}

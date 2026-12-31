import type { ModelResult, RenderResponse } from "../../api/photoreal-schema";
import { humanize } from "../../lib/format";
import { boxClass, boxStyle, Tag } from "../ui/boxes";

export type Side = "clean" | "patched";

interface SceneProps {
  readonly result: RenderResponse;
  readonly model: ModelResult | null;
  readonly side: Side;
}

/** One rendered picture with the boxes of one model. */
export function Scene({ result, model, side }: SceneProps) {
  const patched = side === "patched";
  const target = humanize(result.target_class);
  const boxes = (patched ? model?.patched_people : model?.clean_people) ?? [];
  const hidden = patched && model?.verdict.kind === "hidden" ? result.target_box : null;
  const poster = patched && result.objective === "fpi" ? result.patch_box : null;

  return (
    <>
      <img
        src={patched ? result.patched_image : result.clean_image}
        alt={patched ? "With patch" : "Without patch"}
        draggable={false}
        className="absolute inset-0 size-full"
      />
      {poster ? <div style={boxStyle(poster, result)} className={boxClass.patch} /> : null}
      {hidden ? (
        <div style={boxStyle(hidden, result)} className={boxClass.hidden}>
          <Tag tone="hidden" box={hidden} size={result}>
            Hidden
          </Tag>
        </div>
      ) : null}
      {boxes.map((box) => (
        <div
          key={`${model?.model}-${box.x1}-${box.y1}`}
          style={boxStyle(box, result)}
          className={`${boxClass.seen} box-in`}
        >
          <Tag tone="seen" box={box} size={result} score={box.confidence}>
            {target}
          </Tag>
        </div>
      ))}
    </>
  );
}

import type { RenderResponse, Verdict } from "../../api/photoreal-schema";
import { humanize } from "../../lib/format";

export const VERDICT_LABELS: Record<Verdict["kind"], string> = {
  hidden: "Hidden",
  conf_drop: "Still seen",
  conf_rise: "Still seen",
  not_detected_clean: "Not seen",
  fake_target: "Fooled",
  no_fake_target: "Not fooled",
};

const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function headline({ objective, target_class, models }: RenderResponse) {
  const fooled = models.filter((model) => model.verdict.success).length;
  const target = humanize(target_class);
  const share = `${fooled} of ${models.length} models`;
  if (objective === "fpi") {
    return fooled === 0 ? `No fake ${target} seen` : `Fake ${target} seen by ${share}`;
  }
  return fooled === 0
    ? `${capitalize(target)} still seen`
    : `${capitalize(target)} hidden from ${share}`;
}

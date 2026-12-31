import type { SuiteRates } from "../../api/version-schema";
import { formatRate, humanize } from "../../lib/format";
import { Bar } from "../ui/bars";
import { Section } from "../ui/fields";
import { TESTS } from "./metrics";

const NAMES = new Map([
  ["backlit_indoor_window", "Backlit"],
  ["closeup_smooth_board", "Close up"],
  ["edge_crop_board", "Cut off"],
  ["steep_tilt_oblique", "Steep angle"],
  ["webcam_full_chaos", "Combined"],
  ["obj_motion_fast", "Fast"],
  ["obj_motion_mild", "Slow"],
  ["rolling_shutter", "Rolling shutter"],
  ["rot_motion", "Turning"],
  ["webcam_motion_combo", "Combined"],
  ["backlight_dark", "Dark"],
  ["retinanet_seen", "RetinaNet patch"],
  ["smooth_blur", "Blurred"],
  ["unseen_detector", "Unseen patch"],
  ["webcam_combo", "Combined"],
]);

const conditionName = (id: string) => {
  const blur = /^blur_(\d+)px$/.exec(id)?.[1];
  return blur ? `${Number(blur)} px` : (NAMES.get(id) ?? humanize(id));
};

interface ConditionsProps {
  readonly version: string;
  readonly suites: Readonly<Record<string, SuiteRates>>;
}

/** Recall in every condition of every test, which shows where a version is weak. */
export function Conditions({ version, suites }: ConditionsProps) {
  const tests = TESTS.map(({ id, label }) => ({
    label,
    cells: Object.entries(suites[id]?.cells ?? {}).flatMap(([key, cell]) => {
      const value = cell.tpr_at_5 ?? cell.recall;
      return value === undefined ? [] : [{ key, value }];
    }),
  })).filter(({ cells }) => cells.length > 0);
  if (tests.length === 0) return null;

  return (
    <Section title={`${version} recall by condition`}>
      <div className="grid gap-x-8 gap-y-5 sm:grid-cols-2 xl:auto-cols-fr xl:grid-flow-col xl:grid-cols-none">
        {tests.map(({ label, cells }) => (
          <div key={label}>
            <h3 className="mb-1 text-dim touch:text-[15px]">{label}</h3>
            <ul className="tabular-nums touch:text-[15px]">
              {cells.map(({ key, value }) => (
                <li
                  key={key}
                  className="grid h-7 grid-cols-[minmax(0,104px)_1fr_48px] items-center gap-3 touch:h-9 touch:grid-cols-[120px_1fr_52px]"
                >
                  <span className="truncate text-soft">{conditionName(key)}</span>
                  <Bar value={value} color="var(--mark-good)" className="h-2" />
                  <span className="text-right font-medium text-ink">{formatRate(value)}</span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Section>
  );
}

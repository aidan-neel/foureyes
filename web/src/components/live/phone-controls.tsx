import { CameraRotate, Stop, Trash } from "@phosphor-icons/react";
import { cx } from "../../lib/cx";
import type { LivePatch } from "./geometry";
import type { LiveSession } from "./use-live-session";

interface PhoneControlsProps {
  readonly session: LiveSession;
  readonly patch: LivePatch | null;
  readonly onChoosePatch: () => void;
}

const sideButton =
  "grid size-12 place-items-center overflow-hidden rounded-xl bg-field text-ink transition-[scale] duration-150 active:scale-92";

export function PhoneControls({ session, patch, onChoosePatch }: PhoneControlsProps) {
  const { source, placement, canFlip } = session;
  return (
    <div className="grid shrink-0 grid-cols-[1fr_auto_1fr] items-center px-6 pt-1 pb-3 md:hidden">
      <div className="flex items-center gap-3">
        <button
          type="button"
          aria-label={patch ? `Patch, ${patch.name}` : "Choose patch"}
          onClick={onChoosePatch}
          className={cx(sideButton, placement && "outline-2 outline-offset-2 outline-patch")}
        >
          {patch ? <img src={patch.thumb} alt="" className="size-full object-cover" /> : null}
        </button>
        {placement ? (
          <button
            type="button"
            aria-label="Remove patch"
            onClick={session.removePatch}
            className={cx(sideButton, "fade-in bg-transparent text-dim")}
          >
            <Trash size={22} aria-hidden />
          </button>
        ) : null}
      </div>
      <button
        type="button"
        aria-label="Stop"
        onClick={session.stop}
        className="grid size-[68px] place-items-center rounded-full bg-ink text-shell transition-[scale] duration-150 active:scale-92"
      >
        <Stop size={26} weight="fill" aria-hidden />
      </button>
      <div className="flex justify-end">
        {source === "camera" && canFlip ? (
          <button
            type="button"
            aria-label="Flip camera"
            onClick={() => void session.flipCamera()}
            className={cx(sideButton, "fade-in")}
          >
            <CameraRotate size={24} aria-hidden />
          </button>
        ) : null}
      </div>
    </div>
  );
}

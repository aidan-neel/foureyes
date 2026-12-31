import { type RefObject, useEffect } from "react";

const typing = "input,textarea,select,[role=dialog],[role=textbox],[role=listbox]";

function isBusy({ target, code }: KeyboardEvent) {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.closest(typing)) return true;
  // Space already presses the focused button.
  return code === "Space" && target.closest("button,a,[role=button]") !== null;
}

/** Keys act only while `scope` is on screen, because hidden views stay mounted. */
export function useShortcuts(
  scope: RefObject<HTMLElement | null>,
  actions: Readonly<Record<string, () => void>>,
) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.repeat) return;
      if (event.altKey || event.metaKey || event.ctrlKey) return;
      if (!scope.current?.clientWidth || isBusy(event)) return;
      const action = actions[event.code];
      if (!action) return;
      event.preventDefault();
      action();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
}

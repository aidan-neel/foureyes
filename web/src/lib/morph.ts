import { flushSync } from "react-dom";

const still = window.matchMedia("(prefers-reduced-motion: reduce)");

/** Runs a state change and moves the elements that share a `view-transition-name` to their new place. */
export function morph(change: () => void) {
  if (!document.startViewTransition || still.matches || document.hidden) {
    change();
    return;
  }
  document.startViewTransition(() => flushSync(change));
}

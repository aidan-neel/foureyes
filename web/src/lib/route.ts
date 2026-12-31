import { useSyncExternalStore } from "react";

export const VIEWS = ["live", "photo", "studio", "models"] as const;
export type View = (typeof VIEWS)[number];

const currentView = (): View => VIEWS.find((view) => `#${view}` === window.location.hash) ?? "live";

function subscribe(onChange: () => void) {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
}

export const useView = () => useSyncExternalStore(subscribe, currentView);

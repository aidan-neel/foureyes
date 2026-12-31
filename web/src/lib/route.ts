import { useSyncExternalStore } from "react";

export const VIEWS = ["live", "photo", "studio", "models"] as const;
export type View = (typeof VIEWS)[number];

const parts = () => window.location.hash.slice(1).split("/");
const currentView = (): View => VIEWS.find((view) => view === parts()[0]) ?? "live";
const currentVersion = () => (parts()[0] === "models" ? (parts()[1] ?? null) : null);

function subscribe(onChange: () => void) {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
}

export const useView = () => useSyncExternalStore(subscribe, currentView);

/** The version in an address such as `#models/v13`. */
export const useOpenVersion = () => useSyncExternalStore(subscribe, currentVersion);

export const versionHref = (id: string) => `#models/${id}`;

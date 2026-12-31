import { useSyncExternalStore } from "react";

const STORAGE_KEY = "yolo-patch-forge-theme";
export type Theme = "light" | "dark";

const listeners = new Set<() => void>();
const systemLight = window.matchMedia("(prefers-color-scheme: light)");

function storedTheme(): Theme | null {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

const readTheme = (): Theme => storedTheme() ?? (systemLight.matches ? "light" : "dark");

function applyTheme() {
  document.documentElement.dataset.theme = readTheme();
  const shell = getComputedStyle(document.documentElement).getPropertyValue("--shell").trim();
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", shell);
  for (const listener of listeners) listener();
}

export function startTheme() {
  systemLight.addEventListener("change", applyTheme);
  applyTheme();
}

export function setTheme(theme: Theme) {
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    // Private browsing can block storage. The choice then lasts until reload.
  }
  applyTheme();
}

export const useTheme = () =>
  useSyncExternalStore((listener) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }, readTheme);

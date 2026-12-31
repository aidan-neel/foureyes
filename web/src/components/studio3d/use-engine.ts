import { type RefObject, useLayoutEffect, useState } from "react";
import type { StudioCatalog } from "../../api/studio3d-schema";
import { errorMessage } from "../../hooks/use-resource";
import { createStudioEngine } from "./engine/scene-controller";
import type { StudioEngineHandle, StudioLoadState, StudioTelemetry } from "./studio-types";

interface EngineCallbacks {
  readonly onTelemetry: (telemetry: StudioTelemetry) => void;
  readonly onResize: () => void;
}

/** The callbacks must be stable: a new one rebuilds the whole scene. */
export function useEngine(
  container: RefObject<HTMLElement | null>,
  catalog: StudioCatalog,
  { onTelemetry, onResize }: EngineCallbacks,
) {
  const [engine, setEngine] = useState<StudioEngineHandle | null>(null);
  const [load, setLoad] = useState<StudioLoadState | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  useLayoutEffect(() => {
    const element = container.current;
    if (!element) return;
    let handle: StudioEngineHandle;
    try {
      handle = createStudioEngine(element, catalog, { onLoadState: setLoad, onTelemetry });
      setFailure(null);
    } catch (cause) {
      setFailure(errorMessage(cause));
      return;
    }
    setEngine(handle);
    const observer = new ResizeObserver(() => {
      onResize();
      const { clientWidth, clientHeight } = element;
      if (clientWidth && clientHeight) handle.resize(clientWidth, clientHeight);
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      setEngine(null);
      handle.dispose();
    };
  }, [container, catalog, onTelemetry, onResize]);

  return { engine, load, failure: failure ?? load?.error ?? null };
}
